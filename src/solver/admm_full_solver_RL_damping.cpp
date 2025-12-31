#include "solver/admm_full_solver.h"
#include "mutils/timer.h"
#include "constraint/pin_constraint.h"

#include <Eigen/SparseCore>
#include <Eigen/SparseCholesky>
#include <unsupported/Eigen/SparseExtra>

#include <tbb/parallel_for.h>
#include <tbb/parallel_for_each.h>
#include <tbb/parallel_invoke.h>
#include <mutex>
#include <memory>
#include <random>



void ADMMSolverFull_RL_damping::init() {
	using namespace ADU;
	Timer timer("ADMMSolverFull_RL_damping::init()");

	this->precompute();


	printf("ADMM solver init after precompute\n");

	for (size_t ni = m_nodal_collision_constraint_start; ni < m_nodal_collision_constraint_end; ni++) {
		std::shared_ptr<NodalCollisionConstraint> ct =
			std::static_pointer_cast<NodalCollisionConstraint>(m_constraints[ni]);
		ct->contact_info = nullptr;
		ct->active = false;
	}

	if (coloring_parallel_contact) {
		v_c_list.resize(m_vertices.rows());
		for (int i = 0; i < v_c_list.size(); i++) {
			v_c_list[i].reserve(64);
		}
		color_result.resize(_color_max_num + 1);
		for (int i = 0; i < _color_max_num; i++) {
			color_result[i].reserve(2000);
		}
	}
	if (animator) {
		animator->reset();
		animator->animate_all(m_vertices, m_vertices, m_velocities, this->m_dt);
	}
	// GN
	int nDynVert = static_vert_begin;

	// profile
#ifdef PROFILE_RR
	x_prev.resize(nDynVert, 3);
#endif // PROFILE_RR
	x_prev_a.resize(nDynVert, 3);
	int m = m_;
	//if (parallel) {dim_ = nDynVert;}
	dim_ = nDynVert * 3; 
	current_u_.resize(dim_);
	current_F_.resize(dim_);
	prev_dG_.resize(dim_, m);
	prev_dF_.resize(dim_, m);
	M_.resize(m, m);
	theta_.resize(m);
	dF_scale_.resize(m);
	current_u_.setZero(dim_);
	col_idx_ = 0;


	printf("ADMM solver init done\n");


	/*m_M_flat = SpMatf(nDynVert * 3, nDynVert * 3);
	m_W_c_flat = SpMatf(nDynVert * 3, nDynVert * 3);
	std::vector<Tripf> M_trips;
	std::vector<Tripf> W_c_trips;
	for (int i = 0; i < nDynVert; i++) {
		int idx = i * 3;
		M_trips.emplace_back(idx+0, idx+0, m_M_vec(i));
		M_trips.emplace_back(idx+1, idx+1, m_M_vec(i));
		M_trips.emplace_back(idx+2, idx+2, m_M_vec(i));
		Real w_c_sc = m_W_c.coeffRef(i, i);
		W_c_trips.emplace_back(idx + 0, idx + 0, w_c_sc);
		W_c_trips.emplace_back(idx + 1, idx + 1, w_c_sc);
		W_c_trips.emplace_back(idx + 2, idx + 2, w_c_sc);
	}
	m_M_flat.setFromTriplets(M_trips.begin(), M_trips.end());
	m_W_c_flat.setFromTriplets(M_trips.begin(), M_trips.end());*/

}

void ADMMSolverFull_RL_damping::precompute() {
	using namespace ADU;

	printf("triggered_precompute ADMMSolverFull_RL_damping\n");

	// construct global matrix
	if (m_constraints.size() == 0) {
		throw std::runtime_error("ADMMSolver::init Error: empty constraints");
	}
	int m = m_constraints.size();

	int nDynVert = static_vert_begin;
	//m_M = SpMatf(m_nVert, m_nVert);
	
	
	m_M = SpMatf(nDynVert, nDynVert);
	TripList M_trips;
	for (int vi = 0; vi < nDynVert; vi++) {
		M_trips.emplace_back(vi, vi, m_M_vec(vi));
	}
	m_M.setFromTriplets(M_trips.begin(), M_trips.end());

	// elastic 
	m_dt2DTWeTWeD = SpMatf(nDynVert, nDynVert);
	m_dt2DTWeTWe = SpMatf(nDynVert, m_nCDim);
	m_D = SpMatf(m_nCDim, nDynVert);
	m_W_e = SpMatf(m_nCDim, m_nCDim);

	WeD= SpMatf(m_nCDim, nDynVert);

	printf("triggered_precompute ADMMSolverFull_RL_damping 1\n");

	TripList D_trips;
	TripList We_trips;
	for (int ci = 0; ci < m; ci++) {
		const auto& ct = m_constraints[ci];
		ct->get_D(D_trips, false);
 		for (int i = 0; i < ct->dim; i++) {
			We_trips.emplace_back(ct->start_row + i, ct->start_row + i, ct->w);
		}
	}
	m_D.setFromTriplets(D_trips.begin(), D_trips.end());
	m_W_e.setFromTriplets(We_trips.begin(), We_trips.end());

	printf("triggered_precompute ADMMSolverFull_RL_damping 2\n");


	WeD = m_W_e * m_D;
	m_dt2DTWeTWe = m_dt2 * m_D.transpose() * m_W_e.transpose() * m_W_e;
	m_dt2DTWeTWeD = m_dt2DTWeTWe * m_D;

	// damping
	m_Damp_Mat = SpMatf(nDynVert, nDynVert); // h * k * D_r
	TripList D_d_trips;
	TripList We_d_trips;
	for (int ci = 0; ci < m; ci++) {
		const auto& ct = m_constraints[ci];
		if (ct->type >= 4) continue;
		ct->get_D(D_d_trips, false);
		for (int i = 0; i < ct->dim; i++) {
			We_d_trips.emplace_back(ct->start_row + i, ct->start_row + i, ct->w);
		}
	}

	printf("triggered_precompute ADMMSolverFull_RL_damping 3\n");

	SpMatf Wd(m_nCDim, m_nCDim);
	SpMatf Dd(m_nCDim, nDynVert);
	Wd.setFromTriplets(We_d_trips.begin(), We_d_trips.end());
	Dd.setFromTriplets(D_d_trips.begin(), D_d_trips.end());
	m_Damp_Mat = m_dt * (damp_k_L * Dd.transpose() * Wd * Dd + damp_k_M * m_M);

	printf("triggered_precompute ADMMSolverFull_RL_damping 4\n");

	m_A = SpMatf(nDynVert, nDynVert);
	m_A = m_M + m_dt2DTWeTWeD;
	m_A_damp = m_A + m_Damp_Mat;

	// frictional contact
	
	m_dt2Wc = SpMatf(nDynVert, nDynVert);
	m_W_c = SpMatf(nDynVert, nDynVert);
	if (enable_frictional_contact) {
		TripList Wc_trips;
		if (use_heuristic_W_c) {
			printf("use heuriostic W_c solution:\n");
			Real eigen_val_ii{};
			Real m_ii{};
			Real w_c_i{};
			for (int i = 0; i < nDynVert; i++) {
				if (vinds_surf_set.count(i)) {
					eigen_val_ii = m_A_damp.coeff(i, i);
					m_ii = m_M_vec(i);
					w_c_i = std::max(
						heu_sigma * eigen_val_ii, 
						std::min(heu_beta * m_ii, eigen_val_ii));
					w_c_i *= m_dt_inv * m_dt_inv * 10;
					//printf("vert %d, m= %.6f, eig=%.6f, w=%.6f\n", i, m_ii, eigen_val_ii, w_c_i);
					contact_w_list[i] = w_c_i;
					contact_w_inv_list[i] = 1.0_r / w_c_i;
				}
			}
			printf("end use heuriostic W_c solution:\n");
		}
		else {
			printf("not using heuriostic W_c solution:\n");
			for (int i = 0; i < nDynVert; i++) {
				//Wc_trips.emplace_back(i, i, contact_w);
				if (vinds_surf_set.count(i)) {
					Real m_ii = m_M_vec(i);
					//printf("vert %d, m= %.6f, w=%.6f\n", i, m_ii, contact_w_list(i));
				}
			}
			printf("end not using heuriostic W_c solution:\n");
		}
		for (int i = 0; i < nDynVert; i++) {
			//Wc_trips.emplace_back(i, i, contact_w);
			if (vinds_surf_set.count(i)) {
				Real m_ii = m_M_vec(i);
				Wc_trips.emplace_back(i, i, contact_w_list(i));
			}
		}
		m_W_c.setFromTriplets(Wc_trips.begin(), Wc_trips.end());
		m_dt2Wc = m_dt2 * m_W_c;
	}
	else {
		m_dt2Wc.setZero();
	}

	printf("triggered_precompute ADMMSolverFull_RL_damping 5\n");


	
	m_A_damp += m_dt2Wc;
	m_I = SpMatf(nDynVert, nDynVert);
	m_I.setIdentity();

	//m_A_damp = (1.0_r + damp_k * m_dt_inv) * m_A;
	//m_A_damp = m_A + damp_k * m_dt_inv * m_I;

	

	printf("triggered_precompute ADMMSolverFull_RL_damping 6\n");

	/*m_Pardiso_LLT_solver = std::make_unique<Eigen::PardisoLDLT<Eigen::SparseMatrix<ADU::Real>>>();
	m_Pardiso_LLT_solver->compute(m_A_damp);
	if (m_Pardiso_LLT_solver->info() != Eigen::Success) {
		printf("error LLT pardiso\n");
		exit(-1);
	}*/

	m_Ue = Matf_X3(m_nCDim, 3);
	m_Ue.setZero();
	m_Uc = Matf_X3(nDynVert, 3);
	m_Uc.setZero();

	m_Ue_pre = Matf_X3(m_nCDim, 3);
	m_Ue_pre.setZero();
	m_Uc_pre = Matf_X3(nDynVert, 3);
	m_Uc_pre.setZero();

	if (enable_frictional_contact && prox_query) {
		Gamma_c.reserve(prox_query->max_collision_num);
	}

	// this remain m_nVert
	tangent_vec.resize(m_nVert, 3);
	tangent_vec.setZero();


	// XPBD
	m_M_bar_vec = (m_M + m_dt2Wc);
	m_M_bar_inv_vec = Vecf_X(m_nVert);
	for (int i = 0; i < nDynVert; i++) {
		m_M_bar_inv_vec(i) = 1.0_r / m_M_bar_vec.coeff(i, i);
		if (m_pin_inds_set.count(i)) 
			m_M_bar_inv_vec(i) = 0.0_r;
	}
	
	printf("triggered_precompute ADMMSolverFull_RL_damping 7 end\n");

	if (enable_large_scale) {
		printf("triggered_precompute ADMMSolverFull_RL_damping large scale\n");
		
		m_sub_A_list.resize(mesh_num);
		m_LLT_solver_list.resize(mesh_num);
		for (int i = 0; i < se_idx_list.size(); i++) {
			int st = se_idx_list[i].first;
			int ed = se_idx_list[i].second;

			m_sub_A_list[i] = m_A_damp.block(st, st,
				ed - st, ed - st
			);
			m_LLT_solver_list[i] = std::make_unique<SolverT>();
			m_LLT_solver_list[i]->compute(m_sub_A_list[i]);
		}
	}
	else {
		m_LLT_solver = std::make_unique<SolverT>();
		m_LLT_solver->compute(m_A_damp);
		if (m_LLT_solver->info() != Eigen::Success) {
			ADU::make_exception("ADMMSolver::init LLT failed");
		}
	}

	printf("total vert num = %d\n", nDynVert);
}

void ADMMSolverFull_RL_damping::step() {
	//step_XPBD();
	 step_fast();
	//step_slow();
	//step_GN();
}


void ADMMSolverFull_RL_damping::step_slow() {
	using namespace ADU;
	
	if (out_residual) {
		primal_residual.push_back({});
		dual_residual.push_back({});
		combined_residual.push_back({});
	}
	x_residual.push_back({});
	time_spans.push_back({});

	// for contact stabilization
	//epsilon = 1.0_r / (m_dt2 * kappa + m_dt * beta);
	//gamma = m_dt * kappa / (m_dt * kappa + beta);
	epsilon = 1.0_r / (m_dt2 * kappa + m_dt * beta);
	gamma = m_dt * kappa / (m_dt * kappa + beta);
	printf("%f %f\n", epsilon, gamma / m_dt / m_dt / epsilon);

	int nDynVert = static_vert_begin;

	Matf_X3 x_0(m_nVert, 3);
	Matf_X3 v_0(m_nVert, 3);
	x_0 = m_vertices;
	v_0 = m_velocities;

	// explicit integrate as initial value
	for (int i = 0; i < nDynVert; i++) {
		if (m_pin_inds_set.count(i)) v_0.row(i).setZero();
		else v_0.row(i).y() -= g * m_dt;
	}

	Matf_X3 x_tilde = x_0.block(0, 0, nDynVert, 3) + m_dt * v_0.block(0, 0, nDynVert, 3); // nDynVert * 3
	Matf_X3 M_x_tilde = m_M * x_tilde; // nDynVert * 3
	Matf_X3 b = Matf_X3(nDynVert, 3);
	b.setZero();

	// initial value
	Matf_X3 x_curr(m_nVert, 3);
	Matf_X3 x_prev(m_nVert, 3);
	x_curr.block(0, 0, nDynVert, 3) = x_tilde;
	x_curr.block(nDynVert, 0, m_nVert - nDynVert, 3) = x_0.block(nDynVert, 0, m_nVert - nDynVert, 3);
	x_prev = x_curr;
	Matf_X3 z(m_nCDim, 3);
	z.setZero();
	Matf_X3 DX(m_nCDim, 3);
	DX.setZero();
	
	if (animator) { 
		animator->animate_all(m_vertices, x_curr, v_0, this->m_dt); 
	}
	Matf_X3 b_ini = m_Damp_Mat * x_0.block(0, 0, nDynVert, 3);

	Matf_X3 p(m_nVert, 3); // this should be n*3
	p = v_0;
	
	Matf_X3 z_last, dual_residual_e, primal_residual_e;
	z_last.resizeLike(z);
	dual_residual_e.resizeLike(z);
	primal_residual_e.resizeLike(z);

	Matf_X3 p_last, dual_residual_c, primal_residual_c;
	p_last.resize(nDynVert, 3);
	dual_residual_c.resize(nDynVert, 3);
	primal_residual_c.resize(nDynVert, 3);

	if (!warmstart_Ue) { m_Ue.setZero(); }
	if (!warmstart_Uc) { m_Uc.setZero(); }

	if (enable_frictional_contact) {}

	//x_km1_c = m_Uc;
	//x_km1_e = m_Ue;

	// animate_step
	std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();

	Timer timer("ADMMSolverFull::step()");

	Real temp,temppr,tempdual;

	// ---- AA/contact gating state ----
	size_t prev_num_contacts = 0;
	size_t curr_num_contacts = 0;
	bool contact_changed = false;
	// Anderson restart helper
	auto aa_restart = [&]() {
		if (current_u_.size()) current_u_.setZero();
		if (current_F_.size()) current_F_.setZero();
		if (prev_dF_.size()) prev_dF_.setZero();
		if (prev_dG_.size()) prev_dG_.setZero();
		if (M_.size()) M_.setZero();
		if (theta_.size()) theta_.setZero();
		if (dF_scale_.size()) dF_scale_.setZero();
		col_idx_ = 0;
	};


	for (int admm_it = 0; admm_it < admm_max_iter; admm_it++) {
		Timer per_iteration_timer("per_iteration");

		// collision
		if (m_enable_nodal_obstacle_collision && (admm_it % collision_detection_interval == 0)) {
			Timer collision_timer("static_collision_detection");
			// deactivate all nodal collision constraint
			for (int ci = m_nodal_collision_constraint_start; ci < m_nodal_collision_constraint_end; ci++) {
				auto& nodal_coll_ct = std::static_pointer_cast<NodalCollisionConstraint>(m_constraints[ci]);
				nodal_coll_ct->deactivate();
			}

			// collision detection
			CollisionDetection::collision_detection_nodal_obstacle(
				x_curr, m_obstacles, m_obsContact_infolist);

			// activate nodal collision constraint using contact info
			for (auto& ctinfo : m_obsContact_infolist) {
				auto& ftmp = m_vInd_cInd.find(ctinfo->node_ind);
				if (ftmp == m_vInd_cInd.end()) continue; // may be pin vertices
				int ctidx = ftmp->second;

				auto& nodal_coll_ct = std::static_pointer_cast<NodalCollisionConstraint>(m_constraints[ctidx]);
				nodal_coll_ct->activate(ctinfo, x_0.row(nodal_coll_ct->inds[0]));
			}
		}

		bool reactivate = false;

		if (enable_frictional_contact && prox_query && (admm_it % collision_detection_interval == 0)) {
			reactivate = true;
			Timer collision_timer("dynamic_collision_detection");
			//prox_query->proximal_query(x_curr);
			if (use_CCD) {
				prox_query->proximal_query_with_CCD(x_0, x_curr);
				//prox_query->proximal_query_with_CCD(x_tilde, x_curr);
			}
			else {
				prox_query->proximal_query(x_curr);
			}

			if (use_unique_contact) {
				prox_query->unique_contact();
			}

			if (use_anisotropy) {
				compute_SaSb();
			}
			need_recompute_Scc = true;
			find_contact_islands(); // TODO
			// ---- contact-change detection ----
			curr_num_contacts = 0;
			if (enable_frictional_contact && prox_query) {
				curr_num_contacts = prox_query->contact_info_list.size();
			}
			contact_changed = (curr_num_contacts != prev_num_contacts);
			if (contact_changed) { aa_restart(); }
			prev_num_contacts = curr_num_contacts;

			if (coloring_parallel_contact)
			{
				sequential_greedy_coloring(prox_query->contact_info_list, color_use_random);
			}
		}

		{
			Timer local_project_timer("elastic_local & contact_local");

			tbb::parallel_invoke(
				[&]() {
					//Timer local_project_timer("elastic_local");
					// local
					DX = m_D * x_curr.block(0, 0, nDynVert, 3);
					z = DX + m_Ue;

					if (parallel) {
						tbb::task_arena ta(32);
						ta.execute([&] {
							//tbb::parallel_for(tbb::blocked_range<size_t>(0, m_constraints.size()/* - m_nVert*/), [&](tbb::blocked_range<size_t> r) {
							//	for (size_t ci = r.begin(); ci < r.end(); ci++) {
							//		const auto& ct = m_constraints[ci];
							//		int cdim = ct->dim;
							//		Matf_XX zi = z.block(ct->start_row, 0, cdim, 3);
							//		ct->prox(zi);
							//		z.block(ct->start_row, 0, cdim, 3) = zi;
							//	}
							//	}, tbb::affinity_partitioner{});
							tbb::parallel_for_each(m_constraints.begin(), m_constraints.end(), [&](const std::shared_ptr<Constraint>& ct) {
								int cdim = ct->dim;
								Matf_XX zi = z.block(ct->start_row, 0, cdim, 3);
								ct->prox(zi);
								z.block(ct->start_row, 0, cdim, 3) = zi;
								});

							});
						/*ta.execute([&] {
							tbb::parallel_for(tbb::blocked_range<size_t>(m_constraints.size() - m_nVert, m_constraints.size()), [&](tbb::blocked_range<size_t> r) {
								for (size_t ci = r.begin(); ci < r.end(); ci++) {
									const auto& ct = m_constraints[ci];
									int cdim = ct->dim;
									Matf_XX zi = z.block(ct->start_row, 0, cdim, 3);
									ct->prox(zi);
									z.block(ct->start_row, 0, cdim, 3) = zi;
								}
								}, tbb::static_partitioner{});
							});*/

					}
					else {
						int cdim{};
						for (int ci = 0; ci < m_constraints.size(); ci++) {
							const auto& ct = m_constraints[ci];

							cdim = ct->dim;
							Matf_XX zi = z.block(ct->start_row, 0, cdim, 3);
							ct->prox(zi);
							z.block(ct->start_row, 0, cdim, 3) = zi;
						}
					}
					//// lagrangian
					//m_Ue += DX - z;
				},

				[&]() {
					if (enable_frictional_contact)
					{ // frictional contact
						//Timer local_project_timer("contact_local");

						p.block(0, 0, nDynVert, 3) = 
							(x_curr.block(0, 0, nDynVert, 3) - x_0.block(0, 0, nDynVert, 3) + m_Uc) * m_dt_inv; // p as start velocity 

						if (need_recompute_Scc) {
							compute_Scc();
							need_recompute_Scc = false;
						}

						// project p into feasible set
						project_feasible(p, prox_query->contact_info_list, this->mu, gs_max_iter);

						if (ADMM_VERBOSE) {
							std::cout << "x_curr - x_0 - p * m_dt: \n";
							std::cout << x_curr - x_0 - p * m_dt << "\n";
						}

						//if (reactivate) x_curr = x_0 + p * m_dt;

						//// lagrangian
						//m_Uc += x_curr - x_0 - p * m_dt;
					}
				}

			);
		}

		
		
		{
			Timer local_project_timer("global_propogation");

			// global
			b = M_x_tilde + m_dt2DTWeTWe * (z - m_Ue);
			// friction
			if (enable_frictional_contact) {
				b += m_dt2Wc * (m_dt * p.block(0, 0, nDynVert, 3) + x_0.block(0, 0, nDynVert, 3) - m_Uc);
			}
			// damp
			b += b_ini;
			//b += damp_k * m_dt_inv * m_A * x_0;
			//b += damp_k * m_dt_inv * m_I * x_0;

			//x_curr = m_LLT_solver->solve(b);
			
			if (parallel) {
				tbb::parallel_invoke(
					[&]() {
						x_curr.block(0, 0, nDynVert, 1) = m_LLT_solver->solve(b.col(0));
					},
					[&]() {
						x_curr.block(0, 1, nDynVert, 1) = m_LLT_solver->solve(b.col(1));
					},
					[&]() {
						x_curr.block(0, 2, nDynVert, 1) = m_LLT_solver->solve(b.col(2));
					}
				);
				/*tbb::parallel_for((size_t)0, (size_t)3, [&](size_t coli) {
					x_curr.col(coli) = m_LLT_solver->solve(b.col(coli));
					}, tbb::static_partitioner{});*/
					//x_curr = m_Pardiso_LLT_solver->solve(b);
			}
			else {
				x_curr.block(0, 0, nDynVert, 3) = m_LLT_solver->solve(b);
			}
		}
		DX = m_D * x_curr.block(0, 0, nDynVert, 3);
		primal_residual_e = DX - z;
		m_Ue += primal_residual_e;
		primal_residual_c = x_curr.block(0, 0, nDynVert, 3) - x_0.block(0, 0, nDynVert, 3) - p.block(0, 0, nDynVert, 3) * m_dt;
		m_Uc += primal_residual_c;

		x_residual.back().push_back((x_curr - x_prev).block(0, 0, nDynVert, 3).squaredNorm());
		std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
		std::chrono::duration<double> time_span = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0);
		time_spans.back().push_back(time_span.count());
		x_prev = x_curr;

		if (out_residual) {
			Real primal_r = std::sqrt(primal_residual_e.squaredNorm() + primal_residual_c.squaredNorm());

			dual_residual_e = (m_D.transpose() * m_W_e * (z - z_last));
			dual_residual_c = m_W_c * (p.block(0, 0, nDynVert, 3) - p_last.block(0, 0, nDynVert, 3));
			Real dual_r = std::sqrt(dual_residual_e.squaredNorm() + dual_residual_c.squaredNorm());

			Real combined_r = std::sqrt(primal_r * primal_r + dual_r * dual_r);
			temp = combined_r;
			temppr = primal_r;
			tempdual = dual_r;
			primal_residual.back().push_back(primal_r);
			dual_residual.back().push_back(dual_r);
			combined_residual.back().push_back(combined_r);

			p_last.block(0, 0, nDynVert, 3) = p.block(0, 0, nDynVert, 3);
			z_last = z;
		}
	}


	std::cout <<"11111: " << temp << std::endl;
	std::cout <<"22222: " << temppr << std::endl;
	std::cout <<"33333: " << tempdual << std::endl;

	step_cnt++;

	//std::cout << x_curr;
	m_velocities.block(0, 0, nDynVert, 3) = (x_curr.block(0, 0, nDynVert, 3) - x_0.block(0, 0, nDynVert, 3)) / m_dt;
	m_velocities.block(nDynVert, 0, m_nVert - nDynVert, 3) = v_0.block(nDynVert, 0, m_nVert - nDynVert, 3);
	m_vertices = x_curr;
	//m_vertices.block(0, 0, nDynVert, 3) = x_curr.block(0, 0, nDynVert, 3);

	//// test prox
	//if (prox_query && enable_frictional_contact) {
	//	prox_query->proximal_query(m_vertices);
	//}
}


void ADMMSolverFull_RL_damping::step_fast() {
	using namespace ADU;


	// for contact stabilization
	epsilon = 1.0_r / (m_dt2 * kappa + m_dt * beta);
	gamma = m_dt * kappa / (m_dt * kappa + beta);

	int nDynVert = static_vert_begin;

	Matf_X3 x_0(m_nVert, 3);
	Matf_X3 v_0(m_nVert, 3);
	x_0 = m_vertices;
	v_0 = m_velocities;

	// explicit integrate as initial value
	for (int i = 0; i < nDynVert; i++) {
		if (m_pin_inds_set.count(i)) v_0.row(i).setZero();
		else v_0.row(i).y() -= g * m_dt;
	}

	Matf_X3 x_tilde = x_0.block(0, 0, nDynVert, 3) + m_dt * v_0.block(0, 0, nDynVert, 3); // nDynVert * 3
	Matf_X3 M_x_tilde = m_M * x_tilde; // nDynVert * 3
	Matf_X3 b = Matf_X3(nDynVert, 3);
	b.setZero();

	// initial value
	Matf_X3 x_curr(m_nVert, 3);
	x_curr.block(0, 0, nDynVert, 3) = x_tilde;
	x_curr.block(nDynVert, 0, m_nVert - nDynVert, 3) = x_0.block(nDynVert, 0, m_nVert - nDynVert, 3);

	Matf_X3 prim_residual_Vec(m_nCDim, 3);
	double prim_residual, prev_prim_residual;

	Matf_X3 z(m_nCDim, 3);
	z.setZero();
	Matf_X3 DX(m_nCDim, 3);
	DX.setZero();

	Matf_X3 DX_pre(m_nCDim, 3);
	DX_pre.setZero();


	Matf_X3 z_last, dual_residual_e;
	z_last.resizeLike(z);
	dual_residual_e.resizeLike(z);	
	
	Matf_X3 p_last, dual_residual_c, primal_residual_c;
	p_last.resize(nDynVert, 3);
	dual_residual_c.resize(nDynVert, 3);
	primal_residual_c.resize(nDynVert, 3);

	if (animator) {

		
		animator->animate_all(m_vertices, x_curr, v_0, this->m_dt);
		
	}
	
	Matf_X3 b_ini = m_Damp_Mat * x_0.block(0, 0, nDynVert, 3);

	Matf_X3 p(m_nVert, 3); // this should be n*3
	p = v_0;

	if (!warmstart_Ue) { m_Ue.setZero(); }
	if (!warmstart_Uc) { m_Uc.setZero(); }

	if (enable_frictional_contact) {}

	//x_km1_c = m_Uc;
	//x_km1_e = m_Ue;

	// animate_step
	Timer timer("ADMMSolverFull::step()");
	
#ifdef PROFILE_RR
	x_prev = x_curr;
	rr_list.push_back({});
#endif // PROFILE_RR

	x_prev_a.block(0, 0, nDynVert, 3) = x_curr.block(0, 0, nDynVert, 3);
	col_idx_ = 0;
	//current_u_= (x_pre.block(0, 0, nDynVert, 3)-x_curr.block(0, 0, nDynVert, 3)).transpose().reshaped();
	current_u_.setZero(dim_);
	prim_residual = 0;
	prev_prim_residual = 1e+20;

	//------------------------------------------------------------
//  Anderson/�Ӵ�������ر�����ʼ��
//------------------------------------------------------------
	size_t prev_num_contacts = 0;   // ��һ�νӴ�������
	size_t curr_num_contacts = 0;   // ��ǰ�Ӵ�������
	bool   contact_changed = false; // �Ӵ����ϱ仯��־

	// --- Anderson �������� ---
	auto aa_restart = [&]() {
		current_u_.setZero();
		current_F_.setZero();
		prev_dF_.setZero();
		prev_dG_.setZero();
		M_.setZero();
		theta_.setZero();
		dF_scale_.setZero();
		col_idx_ = 0;
#ifdef _DEBUG
		std::cout << "[AA] restart triggered (contact changed or residual blow-up)\n";
#endif
		};

	for (int admm_it = 0; admm_it < admm_max_iter; admm_it++) {
		
		Timer per_iteration_timer("per_iteration");
		
		// collision
		if (m_enable_nodal_obstacle_collision && (admm_it % collision_detection_interval == 0)) {
			Timer collision_timer("static_collision_detection");
			// deactivate all nodal collision constraint
			for (int ci = m_nodal_collision_constraint_start; ci < m_nodal_collision_constraint_end; ci++) {
				auto& nodal_coll_ct = std::static_pointer_cast<NodalCollisionConstraint>(m_constraints[ci]);
				nodal_coll_ct->deactivate();
			}

			// collision detection
			CollisionDetection::collision_detection_nodal_obstacle(
				x_curr, m_obstacles, m_obsContact_infolist);

			// activate nodal collision constraint using contact info
			for (auto& ctinfo : m_obsContact_infolist) {
				auto& ftmp = m_vInd_cInd.find(ctinfo->node_ind);
				if (ftmp == m_vInd_cInd.end()) continue; // may be pin vertices
				int ctidx = ftmp->second;

				auto& nodal_coll_ct = std::static_pointer_cast<NodalCollisionConstraint>(m_constraints[ctidx]);
				nodal_coll_ct->activate(ctinfo, x_0.row(nodal_coll_ct->inds[0]));
			}
		}


		if (enable_frictional_contact && prox_query && (admm_it % collision_detection_interval == 0)) {
			Timer collision_timer("dynamic_collision_detection");
			//prox_query->proximal_query(x_curr);
			if (use_CCD) {
				prox_query->proximal_query_with_CCD(x_0, x_curr);
				//prox_query->proximal_query_with_CCD(x_tilde, x_curr);
			}
			else {
				prox_query->proximal_query(x_curr);
			}

			if (use_unique_contact) {
				prox_query->unique_contact();
			}

			if (use_anisotropy) {
				compute_SaSb();
			}
			need_recompute_Scc = true;
			find_contact_islands(); // TODO
			
		}

		//{
		//	
		//	if (parallel) {
		//		Timer local_project_timer("elastic_local");
		//		tbb::task_arena ta(32);
		//		DX = m_D * x_curr.block(0, 0, nDynVert, 3);
		//		z = DX + m_Ue;
		//		ta.execute([&] {
		//			tbb::parallel_for_each(m_constraints.begin(), m_constraints.end(), [&](const std::shared_ptr<Constraint>& ct) {
		//				int cdim = ct->dim;
		//				Matf_XX zi = z.block(ct->start_row, 0, cdim, 3);
		//				ct->prox(zi);
		//				z.block(ct->start_row, 0, cdim, 3) = zi;
		//				});
		//			});
		//	}
		//	if (enable_frictional_contact)
		//	{ // frictional contact
		//		//Timer local_project_timer("contact_local");

		//		Timer local_project_timer("contact_local");
		//		p.block(0, 0, nDynVert, 3) =
		//			(x_curr.block(0, 0, nDynVert, 3) - x_0.block(0, 0, nDynVert, 3) + m_Uc) * m_dt_inv; // p as start velocity 

		//		if (need_recompute_Scc) {
		//			compute_Scc();
		//			need_recompute_Scc = false;
		//		}

		//		// project p into feasible set
		//		project_feasible(p, prox_query->contact_info_list, this->mu, gs_max_iter);
		//	}
		//		
		//}

		{
			Timer local_project_timer("elastic_local & contact_local");

			tbb::parallel_invoke(
				[&]() {
					//Timer local_project_timer("elastic_local");
					// local
					DX = m_D * x_curr.block(0, 0, nDynVert, 3);
					z = DX + m_Ue;

					if (parallel) {
						tbb::parallel_for_each(m_constraints.begin(), m_constraints.end(), [&](const std::shared_ptr<Constraint>& ct) {
							int cdim = ct->dim;
							Matf_XX zi = z.block(ct->start_row, 0, cdim, 3);
							ct->prox(zi);
							z.block(ct->start_row, 0, cdim, 3) = zi;
							});

						prim_residual_Vec = WeD*x_curr.block(0, 0, nDynVert, 3) - m_W_e* z;

						prim_residual = prim_residual_Vec.norm();


						if (prev_prim_residual < prim_residual)
						{
							//reset_all
							x_curr = x_prev_a;

							current_u_.setZero(dim_);
							col_idx_ = 0;
							DX = DX_pre;
							m_Uc = m_Uc_pre;
							m_Ue = m_Ue_pre;

							z = DX + m_Ue;

							tbb::parallel_for_each(m_constraints.begin(), m_constraints.end(), [&](const std::shared_ptr<Constraint>& ct) {
								int cdim = ct->dim;
								Matf_XX zi = z.block(ct->start_row, 0, cdim, 3);
								ct->prox(zi);
								z.block(ct->start_row, 0, cdim, 3) = zi;
								});

							// Recompute the residual
							prim_residual_Vec = WeD * x_curr.block(0, 0, nDynVert, 3) - m_W_e * z;
							prim_residual = prim_residual_Vec.norm();
			
						}

					}
					else {
						int cdim{};
						for (int ci = 0; ci < m_constraints.size(); ci++) {
							const auto& ct = m_constraints[ci];

							cdim = ct->dim;
							Matf_XX zi = z.block(ct->start_row, 0, cdim, 3);
							ct->prox(zi);
							z.block(ct->start_row, 0, cdim, 3) = zi;
						}
					}
					//// lagrangian
					//m_Ue += DX - z;
				},

				[&]() {
					if (enable_frictional_contact)
					{ // frictional contact
						//Timer local_project_timer("contact_local");

						p.block(0, 0, nDynVert, 3) =
							(x_curr.block(0, 0, nDynVert, 3) - x_0.block(0, 0, nDynVert, 3) + m_Uc) * m_dt_inv; // p as start velocity 

						if (need_recompute_Scc) {
							compute_Scc();
							need_recompute_Scc = false;
						}

						// project p into feasible set
						project_feasible(p, prox_query->contact_info_list, this->mu, gs_max_iter);

						if (ADMM_VERBOSE) {
							std::cout << "x_curr - x_0 - p * m_dt: \n";
							std::cout << x_curr - x_0 - p * m_dt << "\n";
						}

						//if (reactivate) x_curr = x_0 + p * m_dt;

						//// lagrangian
						//m_Uc += x_curr - x_0 - p * m_dt;
					}
				}

			);
		}

		{
			Timer local_project_timer("global_propogation");

			// global
			b = M_x_tilde + m_dt2DTWeTWe * (z - m_Ue);
			// friction
			if (enable_frictional_contact) {
				b += m_dt2Wc * (m_dt * p.block(0, 0, nDynVert, 3) + x_0.block(0, 0, nDynVert, 3) - m_Uc);
			}
			// damp
			b += b_ini;
			//b += damp_k * m_dt_inv * m_A * x_0;
			//b += damp_k * m_dt_inv * m_I * x_0;

			//x_curr = m_LLT_solver->solve(b);
			if (enable_large_scale) {
				//printf("large scale global propogation: admm_iter=%d\n", admm_it);

				std::vector<int> idx_vec(mesh_num);
				std::iota(idx_vec.begin(), idx_vec.end(), 0);
				tbb::parallel_for_each(idx_vec.begin(), idx_vec.end(), [&](int mesh_id) {
					int st = se_idx_list[mesh_id].first;
					int ed = se_idx_list[mesh_id].second;
					auto& sub_b = b.block(st, 0, ed-st, 3);
					x_curr.block(st, 0, ed - st, 3) = m_LLT_solver_list[mesh_id]->solve(sub_b);
					});
			}
			else {
				if (parallel) {
					tbb::parallel_invoke(
						[&]() {
							x_curr.block(0, 0, nDynVert, 1) = m_LLT_solver->solve(b.col(0));
						},
						[&]() {
							x_curr.block(0, 1, nDynVert, 1) = m_LLT_solver->solve(b.col(1));
						},
						[&]() {
							x_curr.block(0, 2, nDynVert, 1) = m_LLT_solver->solve(b.col(2));
						}
					);
					/*tbb::parallel_for((size_t)0, (size_t)3, [&](size_t coli) {
						x_curr.col(coli) = m_LLT_solver->solve(b.col(coli));
						}, tbb::static_partitioner{});*/
						//x_curr = m_Pardiso_LLT_solver->solve(b);
				}
				else {
					x_curr.block(0, 0, nDynVert, 3) = m_LLT_solver->solve(b);
				}
			}
		}

		
		
		// ---- Anderson acceleration (guarded) ----
		// Baseline residual after global solve
		ADU::Matf_X3 prim_vec_after = WeD * x_curr.block(0, 0, nDynVert, 3) - m_W_e * z;
		double prim_residual_after = prim_vec_after.norm();

		// Frequency & safety gates
		const int aa_interval = 4;   // try AA every 4 ADMM its
		const int aa_warmup   = 2;   // skip first 2 iterations
		const int contact_cap = 200; // do not AA if too many contacts

		bool try_aa = (!contact_changed)
			&& (prim_residual_after <= prev_prim_residual || admm_it <= 1)
			&& (admm_it >= aa_warmup)
			&& (admm_it % aa_interval == 0)
			&& ( (int)curr_num_contacts <= contact_cap );

		if (try_aa) {
			// build Anderson input
			ADU::Matf_X3 r_u_mat = x_curr.block(0, 0, nDynVert, 3) - x_prev_a.block(0, 0, nDynVert, 3);
			ADU::Vecf_X f_t = r_u_mat.transpose().reshaped();

			ADU::Vecf_X f_temp = compute(f_t, admm_it);
			ADU::Matf_X3 r_u_aa = f_temp.reshaped(nDynVert, 3);

			// trust region on per-vertex displacement
			const double trust_radius = 0.01; // fallback if no mesh avg edge length available
			double scale_ratio = 1.0;
			for (int i = 0; i < nDynVert; ++i) {
				double d = r_u_aa.row(i).norm();
				if (d > trust_radius) {
					double r = trust_radius / d;
					if (r < scale_ratio) scale_ratio = r;
				}
			}
			if (scale_ratio < 1.0) r_u_aa *= scale_ratio;

			// line search with projections
			double tau = 1.0;
			const double tau_min = 1.0 / 64.0;
			bool accepted = false;

			ADU::Matf_X3 x_trial(nDynVert,3), DX_trial(m_nCDim,3), z_trial(m_nCDim,3);

			while (true) {
				x_trial = x_curr.block(0,0,nDynVert,3) - tau * r_u_aa;

				// contact feasible projection on velocity
				if (enable_frictional_contact && prox_query && !prox_query->contact_info_list.empty()) {
					p.block(0,0,nDynVert,3) = (x_trial - x_0.block(0,0,nDynVert,3) + m_Uc) * m_dt_inv;
					if (need_recompute_Scc) { compute_Scc(); need_recompute_Scc = false; }
					project_feasible(p, prox_query->contact_info_list, this->mu, gs_max_iter);
				}

				// elastic prox on z
				DX_trial = m_D * x_trial;
				z_trial  = DX_trial + m_Ue;
				if (parallel) {
					tbb::parallel_for_each(m_constraints.begin(), m_constraints.end(), [&](const std::shared_ptr<Constraint>& ct) {
						int cdim = ct->dim;
						ADU::Matf_XX zi = z_trial.block(ct->start_row, 0, cdim, 3);
						ct->prox(zi);
						z_trial.block(ct->start_row, 0, cdim, 3) = zi;
					});
				} else {
					for (auto &ct : m_constraints) {
						int cdim = ct->dim;
						ADU::Matf_XX zi = z_trial.block(ct->start_row, 0, cdim, 3);
						ct->prox(zi);
						z_trial.block(ct->start_row, 0, cdim, 3) = zi;
					}
				}

				ADU::Matf_X3 prim_vec_trial = WeD * x_trial - m_W_e * z_trial;
				double trial_res = prim_vec_trial.norm();
				bool accept = (trial_res <= prim_residual_after * 0.995);
				if (accept) {
					x_curr.block(0,0,nDynVert,3) = x_trial;
					z = z_trial;
					accepted = true;
					break;
				} else {
					tau *= 0.5;
					if (tau < tau_min) break;
				}
			}
		}

		// update baseline for next Anderson input
		x_prev_a.block(0, 0, nDynVert, 3) = x_curr.block(0, 0, nDynVert, 3);
m_Uc_pre = m_Uc;
		m_Ue_pre = m_Ue;
		DX_pre = DX;
		
		DX = m_D * x_curr.block(0, 0, nDynVert, 3);
		m_Ue += DX - z;
		m_Uc += x_curr.block(0, 0, nDynVert, 3) - x_0.block(0, 0, nDynVert, 3) - p.block(0, 0, nDynVert, 3) * m_dt;

		p_last.block(0, 0, nDynVert, 3) = p.block(0, 0, nDynVert, 3);
		z_last = z;
		
#ifdef PROFILE_RR
		Real res = (x_curr - x_prev).norm() / x_curr.norm();
		rr_list.back().push_back(res);
		x_prev = x_curr;
#endif // PROFILE_RR

	}
	
	step_cnt++;

	//std::cout << x_curr;
	m_velocities.block(0, 0, nDynVert, 3) = (x_curr.block(0, 0, nDynVert, 3) - x_0.block(0, 0, nDynVert, 3)) / m_dt;
	m_velocities.block(nDynVert, 0, m_nVert - nDynVert, 3) = v_0.block(nDynVert, 0, m_nVert - nDynVert, 3);
	m_vertices = x_curr;
	//m_vertices.block(0, 0, nDynVert, 3) = x_curr.block(0, 0, nDynVert, 3);

	//// test prox
	//if (prox_query && enable_frictional_contact) {
	//	prox_query->proximal_query(m_vertices);
	//}
}



ADU::Vecf_X ADMMSolverFull_RL_damping::compute(ADU::Vecf_X g,int admm_it) {

	assert(admm_it >= 0);
	std::cout << "1234" << std::endl;

	ADU::Vecf_X G(dim_);
	 G = g;

	 current_F_ = G - current_u_;

	if (admm_it == 0) {
		//std::cout << current_u_[0]<< current_u_[1];
		prev_dF_.col(0) = -current_F_;
		prev_dG_.col(0) = -G;
		current_u_ = G;
	}
	else {
		prev_dF_.col(col_idx_) += current_F_;
		prev_dG_.col(col_idx_) += G;

		double eps = 1e-14;
		double scale = std::max(eps, prev_dF_.col(col_idx_).norm());

		dF_scale_(col_idx_) = scale;
		prev_dF_.col(col_idx_) /= scale;

		int m_k = std::min(m_, admm_it);

		if (m_k == 1) {
			theta_(0) = 0;
			double dF_sqrnorm = prev_dF_.col(col_idx_).squaredNorm();
			M_(0, 0) = dF_sqrnorm;
			double dF_norm = std::sqrt(dF_sqrnorm);

			if (dF_norm > eps) {
				// compute theta = (dF * F) / (dF * dF)
				theta_(0) = (prev_dF_.col(col_idx_) / dF_norm).dot(
					current_F_ / dF_norm);
			}
		}
		else {
			// Update the normal equation matrix, for the column and row corresponding to the new dF column
			ADU::Vecf_X new_inner_prod = (prev_dF_.col(col_idx_).transpose()
				* prev_dF_.block(0, 0, dim_, m_k)).transpose();
			M_.block(col_idx_, 0, 1, m_k) = new_inner_prod.transpose();
			M_.block(0, col_idx_, m_k, 1) = new_inner_prod;

			// Solve normal equation
			cod_.compute(M_.block(0, 0, m_k, m_k));
			theta_.head(m_k) = cod_.solve(
				prev_dF_.block(0, 0, dim_, m_k).transpose() * current_F_);
		}
		current_u_ = G - prev_dG_.block(0, 0, dim_, m_k) * ((theta_.head(m_k).array() / dF_scale_.head(m_k).array()).matrix());

		col_idx_ = (col_idx_ + 1) % m_;
		prev_dF_.col(col_idx_) = -current_F_;
		prev_dG_.col(col_idx_) = -G;
	}

	return current_u_;
}

void ADMMSolverFull_RL_damping::step_XPBD() {
	using namespace ADU;

	// for contact stabilization
	epsilon = 1.0_r / (m_dt2 * kappa + m_dt * beta);
	gamma = m_dt * kappa / (m_dt * kappa + beta);

	int nDynVert = static_vert_begin;

	// pin
	for (auto& ct : m_constraints) {
		if (ct->type == 4) {
			auto& pct = std::static_pointer_cast<PinConstraint>(ct);
			m_vertices.row(ct->inds[0]) = pct->pin_poistion;
		}
	}

	Matf_X3 x_0(m_nVert, 3);
	Matf_X3 v_0(m_nVert, 3);
	x_0 = m_vertices;
	v_0 = m_velocities;

	// explicit integrate as initial value
	for (int i = 0; i < nDynVert; i++) {
		if (m_pin_inds_set.count(i)) v_0.row(i).setZero();
		else v_0.row(i).y() -= g * m_dt;
	}

	Matf_X3 x_tilde = x_0.block(0, 0, nDynVert, 3) + m_dt * v_0.block(0, 0, nDynVert, 3); // nDynVert * 3
	Matf_X3 M_x_tilde = m_M * x_tilde; // nDynVert * 3
	Matf_X3 b = Matf_X3(nDynVert, 3);
	b.setZero();

	// initial value
	Matf_X3 x_curr(m_nVert, 3);
	x_curr.block(0, 0, nDynVert, 3) = x_tilde;
	x_curr.block(nDynVert, 0, m_nVert - nDynVert, 3) = x_0.block(nDynVert, 0, m_nVert - nDynVert, 3);
	Matf_X3 z(m_nCDim, 3);
	z.setZero();
	Matf_X3 DX(m_nCDim, 3);
	DX.setZero();

	if (animator) {
		animator->animate_all(m_vertices, x_curr, v_0, this->m_dt);
	}

	
	Matf_X3 b_ini = m_Damp_Mat * x_0.block(0, 0, nDynVert, 3);

	Matf_X3 p(m_nVert, 3); // this should be n*3
	p = v_0;

	if (!warmstart_Ue) { m_Ue.setZero(); }
	if (!warmstart_Uc) { m_Uc.setZero(); }

	if (enable_frictional_contact) {}

	//x_km1_c = m_Uc;
	//x_km1_e = m_Ue;

	// animate_step
	Timer timer("ADMMSolverFull::step()");

	for (int admm_it = 0; admm_it < admm_max_iter; admm_it++) {
		Timer per_iteration_timer("per_iteration");

		if (enable_frictional_contact && prox_query && (admm_it % collision_detection_interval == 0)) {
			Timer collision_timer("dynamic_collision_detection");
			//prox_query->proximal_query(x_curr);
			if (use_CCD) {
				prox_query->proximal_query_with_CCD(x_0, x_curr);
				//prox_query->proximal_query_with_CCD(x_tilde, x_curr);
			}
			else {
				prox_query->proximal_query(x_curr);
			}

			if (use_unique_contact) {
				prox_query->unique_contact();
			}

			if (use_anisotropy) {
				compute_SaSb();
			}
			need_recompute_Scc = true;
		}

		if (enable_frictional_contact)
		{ // frictional contact
			Timer local_project_timer("contact_local");

			p.block(0, 0, nDynVert, 3) =
				(x_curr.block(0, 0, nDynVert, 3) - x_0.block(0, 0, nDynVert, 3) + m_Uc) * m_dt_inv; // p as start velocity 

			if (need_recompute_Scc) {
				compute_Scc();
				need_recompute_Scc = false;
			}

			// project p into feasible set
			project_feasible(p, prox_query->contact_info_list, this->mu, gs_max_iter);

			if (ADMM_VERBOSE) {
				std::cout << "x_curr - x_0 - p * m_dt: \n";
				std::cout << x_curr - x_0 - p * m_dt << "\n";
			}
		}

		{
			int cur_iter = 0;

			Matf_X3 b_xpbd = -m_dt * p - x_0 + m_Uc + x_curr;
			//Matf_X3 b_xpbd = -m_dt * p - x_tilde + m_Uc;
			Matf_X3 beta_xpbd = b_xpbd;
			for (int i = 0; i < beta_xpbd.rows(); i++) {
				beta_xpbd.row(i) *= m_dt2 * m_M_bar_inv_vec(i) * m_W_c.coeff(i, i);
			}
			
			while (cur_iter < m_maxXPBDIterations) {
				for (unsigned int ci = 0; ci < m_XPBDconstraints.size(); ci++)
				{
					m_XPBDconstraints[ci]->updateConstraint();
					m_XPBDconstraints[ci]->solvePositionConstraint(x_curr, beta_xpbd, m_M_bar_inv_vec, cur_iter, m_dt);
				}
				cur_iter++;
			}

			x_curr -= beta_xpbd;
		}

		m_Uc += x_curr.block(0, 0, nDynVert, 3) - x_0.block(0, 0, nDynVert, 3) - p.block(0, 0, nDynVert, 3) * m_dt;
	}

	step_cnt++;

	m_velocities.block(0, 0, nDynVert, 3) = (x_curr.block(0, 0, nDynVert, 3) - x_0.block(0, 0, nDynVert, 3)) / m_dt;
	m_velocities.block(nDynVert, 0, m_nVert - nDynVert, 3) = v_0.block(nDynVert, 0, m_nVert - nDynVert, 3);
	m_vertices = x_curr;
}


void ADMMSolverFull_RL_damping::compute_Scc(bool is_XPBD ) {
	using namespace ADU;
	auto& contacts = prox_query->contact_info_list;
	size_t nContact = contacts.size();

	Gamma_c.resize(nContact, Vecf_4::Zero());
	K_c.resize(nContact, Vecf_3::Zero());
	//Real Sc_W{};

	if (!is_XPBD) {
		tbb::parallel_for(tbb::blocked_range<size_t>(0, nContact), [&](const tbb::blocked_range<size_t>& r) {
			Real Sc{};
			for (size_t ci = r.begin(); ci < r.end(); ci++) {
				const auto& ct = contacts[ci];
				// TODO: only correct when w_j is all the same
				/*Sc_W = ct.bary.squaredNorm() + epsilon;
				Gamma_c[ci] = ct.bary / Sc_W;*/
				Sc = epsilon;
				//Sc = 0;
				for (int i = 0; i < 4; i++) {
					Sc += ct.bary[i] * ct.bary[i] * (contact_w_inv_list(ct.vinds[i]));
				}
				for (int i = 0; i < 4; i++) {
					if (contact_w_list(ct.vinds[i]) > 1e7_r) Gamma_c[ci](i) = 0;
					else Gamma_c[ci](i) = ct.bary[i] / (Sc * contact_w_list(ct.vinds[i]));
				}
				/*if (ADMM_VERBOSE) {
					printf("Gamma_c[%d]: %f %f %f %f\n", ci,
						Gamma_c[ci](0), Gamma_c[ci](1), Gamma_c[ci](2), Gamma_c[ci](3));
				}*/
				// precompute k
				// k_c = 1 / dt * h_cN * n
				//K_c[ci] = this->m_dt_inv * ct.h_cN * ct.normal * gamma * (1.0_r - 2 * epsilon);
				K_c[ci] = this->m_dt_inv * ct.h_cN * ct.normal * gamma;
			}
			});
	}
	else {
		tbb::parallel_for(tbb::blocked_range<size_t>(0, nContact), [&](const tbb::blocked_range<size_t>& r) {
			Real Sc{};
			for (size_t ci = r.begin(); ci < r.end(); ci++) {
				const auto& ct = contacts[ci];
				// TODO: only correct when w_j is all the same
				/*Sc_W = ct.bary.squaredNorm() + epsilon;
				Gamma_c[ci] = ct.bary / Sc_W;*/
				Sc = epsilon;
				for (int i = 0; i < 4; i++) {
					Sc += ct.bary[i] * ct.bary[i] * (m_M_inv_vec(ct.vinds[i]));
				}
				for (int i = 0; i < 4; i++) {
					if (m_M_vec(ct.vinds[i]) > 1e7_r) Gamma_c[ci](i) = 0;
					else Gamma_c[ci](i) = ct.bary[i] / (Sc * m_M_vec(ct.vinds[i]));
				}
				/*if (ADMM_VERBOSE) {
					printf("Gamma_c[%d]: %f %f %f %f\n", ci,
						Gamma_c[ci](0), Gamma_c[ci](1), Gamma_c[ci](2), Gamma_c[ci](3));
				}*/
				// precompute k
				// k_c = 1 / dt * h_cN * n
				K_c[ci] = this->m_dt_inv * ct.h_cN * ct.normal * gamma;
			}
			});
	}

	//Real Sc{};
	//for (int ci = 0; ci < nContact; ci++) {
	//	const auto& ct = contacts[ci];
	//	// TODO: only correct when w_j is all the same
	//	/*Sc_W = ct.bary.squaredNorm() + epsilon;
	//	Gamma_c[ci] = ct.bary / Sc_W;*/
	//	Sc = epsilon;
	//	for (int i = 0; i < 4; i++) {
	//		Sc += ct.bary[i] * ct.bary[i] * (contact_w_inv_list(ct.vinds[i]));
	//	}
	//	for (int i = 0; i < 4; i++) {
	//		Gamma_c[ci](i) = ct.bary[i] / (Sc * contact_w_list(ct.vinds[i]));
	//	}
	//	/*if (ADMM_VERBOSE) {
	//		printf("Gamma_c[%d]: %f %f %f %f\n", ci,
	//			Gamma_c[ci](0), Gamma_c[ci](1), Gamma_c[ci](2), Gamma_c[ci](3));
	//	}*/
	//	// precompute k
	//	// k_c = 1 / dt * h_cN * n
	//	K_c[ci] = this->m_dt_inv * ct.h_cN * ct.normal * gamma;
	//}
}

void ADMMSolverFull_RL_damping::project_feasible(ADU::Matf_X3& p,
	ProximalQuery::ContactInfoList& contacts,
	ADU::Real mu, size_t max_GS_iter)
{
	if (use_NNCG) {
		//_project_feasible_NNCG(p, contacts, mu, max_GS_iter);
	}
	else {
		_project_feasible_plain(p, contacts, mu, max_GS_iter);
	}
}

void ADMMSolverFull_RL_damping::_project_feasible_plain(ADU::Matf_X3& p,
	ProximalQuery::ContactInfoList& contacts,
	ADU::Real mu, size_t max_GS_iter)
{
	// p: current velocity
	// notion: r_c lies in contact_info
	using namespace ADU;

	size_t nContact = contacts.size();

	tbb::parallel_for(tbb::blocked_range<size_t>(0, nContact), [&](const tbb::blocked_range<size_t>& r) {
		for (int ci = r.begin(); ci < r.end(); ci++) {
			const auto& ct = contacts[ci];
			for (size_t k = 0; k < 4; k++) {
				size_t j = ct.vinds[k];
				if (j < static_vert_begin) {
					p.row(j) += Gamma_c[ci](k) * ct.r_c;
				}
			}
		}
		});


	//if (nContact > 100000) {
	if (false) {
			int tnum = 4;
		if (nContact > 120000) tnum = 4;
		if (nContact > 150000) tnum = 8;
		auto& ta = tbb::task_arena(tnum);
		//size_t grain_size = nContact / 8;
		for (size_t gs_iter = 0; gs_iter < max_GS_iter; gs_iter++) {
			ta.execute([&]() {
				tbb::parallel_for(tbb::blocked_range<size_t>(0, nContact),
				[&](const tbb::blocked_range<size_t>& r)
					{
						Vecf_3 u{};
						Vecf_3 u_star{};
						Vecf_3 u_star_new{};
						Real u_star_N{};
						Vecf_3 u_star_T{};
						Real tau{};
						Real alpha{};
						for (int ci = r.begin(); ci < r.end(); ci++) {
							auto& ct = contacts[ci];
							const auto& vinds = ct.vinds;
							u = ct.bary[0] * p.row(vinds[0]) +
								ct.bary[1] * p.row(vinds[1]) +
								ct.bary[2] * p.row(vinds[2]) +
								ct.bary[3] * p.row(vinds[3]);

							u += K_c[ci];
							u_star = u - ct.r_c;

							// project u_star to satisfy coulomb law
							const auto& normal = ct.normal;
							//u_star_N = normal.dot(u_star);
							u_star_N = normal.dot(u);
							u_star_T = u_star - u_star_N * normal;

							if (u_star_N < 0) {
								if (!use_anisotropy) {
									tau = u_star_T.norm();
									alpha = -mu * u_star_N;
									u_star_N = 0;
									if (tau <= alpha) {
										u_star_T = Vecf_3::Zero();
									}
									else {
										u_star_T = (1.0_r - alpha / tau) * u_star_T;
									}
								}
								else {
									ADU::Real mu_t_curr = ct.d * mu_t + (1 - ct.d) * mu;
									ADU::Real mu_b_curr = ct.d * mu_b + (1 - ct.d) * mu;
									const ADU::Vecf_3& t = (ct.Sm - ct.Sm.dot(normal) * normal).normalized();
									const ADU::Vecf_3& b = normal.cross(t).normalized();
									Real tau_t = u_star_T.dot(t);
									Real tau_b = u_star_T.dot(b);
									Real alpha_t = -mu_t_curr * u_star_N;
									Real alpha_b = -mu_b_curr * u_star_N;
									u_star_N = 0;
									u_star_T.setZero();
									if (std::abs(tau_b) > alpha_b) {
										u_star_T += (1.0_r - alpha_b / std::abs(tau_b)) * tau_b * b;
									}
									if (std::abs(tau_t) > alpha_t) {
										u_star_T += (1.0_r - alpha_t / std::abs(tau_t)) * tau_t * t;
									}
								}
							}

							// update force
							u_star_new = u_star_N * ct.normal + u_star_T;
							ct.r_c += u_star_new - u;

							// update P using r_c
							for (size_t k = 0; k < 4; k++) {
								size_t j = ct.vinds[k];
								//p.row(j) += Gamma_c[ci](k) * (u_star_new - u);
								if (j < static_vert_begin) p.row(j) += Gamma_c[ci](k) * (u_star_new - u);
							}
						}
					},
					tbb::static_partitioner{}
			);
				});
		}
	}
	else {
		Vecf_3 u{};
		Vecf_3 u_star{};
		Vecf_3 u_star_new{};
		Real u_star_N{};
		Vecf_3 u_star_T{};
		Real tau{};
		Real alpha{};
		for (size_t gs_iter = 0; gs_iter < max_GS_iter; gs_iter++) {
			for (int ci = 0; ci < nContact; ci++) {
				auto& ct = contacts[ci];
				const auto& vinds = ct.vinds;
				u = ct.bary[0] * p.row(vinds[0]) +
					ct.bary[1] * p.row(vinds[1]) +
					ct.bary[2] * p.row(vinds[2]) +
					ct.bary[3] * p.row(vinds[3]);

				u += K_c[ci];
				//u *= (1.0_r - 2 * epsilon);

				u_star = u - ct.r_c;

				// project u_star to satisfy coulomb law
				const auto& normal = ct.normal;
				u_star_N = normal.dot(u_star);
				//u_star_N = normal.dot(u);
				u_star_T = u_star - u_star_N * normal;

				if (u_star_N < 0) {
					if (!use_anisotropy) {
						tau = u_star_T.norm();
						alpha = -mu * u_star_N;
						//u_star_N = - u_star_N * 0.1 ;
						u_star_N = 0;
						if (tau <= alpha) {
							u_star_T = Vecf_3::Zero();
						}
						else {
							u_star_T = (1.0_r - alpha / tau) * u_star_T;
						}
					}
					else {
						ADU::Real mu_t_curr = ct.d * mu_t + (1 - ct.d) * mu;
						ADU::Real mu_b_curr = ct.d * mu_b + (1 - ct.d) * mu;
						const ADU::Vecf_3& t = (ct.Sm - ct.Sm.dot(normal) * normal).normalized();
						const ADU::Vecf_3& b = normal.cross(t).normalized();
						Real tau_t = u_star_T.dot(t);
						Real tau_b = u_star_T.dot(b);
						Real alpha_t = -mu_t_curr * u_star_N;
						Real alpha_b = -mu_b_curr * u_star_N;
						u_star_N = 0;
						u_star_T.setZero();
						if (std::abs(tau_b) > alpha_b) {
							u_star_T += (1.0_r - alpha_b / std::abs(tau_b)) * tau_b * b;
						} 
						if (std::abs(tau_t) > alpha_t) {
							u_star_T += (1.0_r - alpha_t / std::abs(tau_t)) * tau_t * t;
						}
					}
				}

				// update force
				u_star_new = u_star_N * ct.normal + u_star_T;
				ct.r_c += u_star_new - u;

				// update P using r_c
				for (size_t k = 0; k < 4; k++) {
					size_t j = ct.vinds[k];
					//p.row(j) += Gamma_c[ci](k) * (u_star_new - u);
					if (j < static_vert_begin) p.row(j) += Gamma_c[ci](k) * (u_star_new - u);
				}
			}
		}
	}

	if (ADMM_VERBOSE) {
		printf("--------------------------------\n");
		printf("r_c:\n");
		for (int ci = 0; ci < nContact; ci++) {
			const auto& ct = contacts[ci];
			printf("%f %f %f\n", ct.r_c.x(), ct.r_c.y(), ct.r_c.z());
		}
	}
}



void ADMMSolverFull_RL_damping::compute_SaSb() {
	using namespace ADU;

	auto& contacts = prox_query->contact_info_list;

	tbb::parallel_for(tbb::blocked_range<size_t>(0, contacts.size()), [&](const tbb::blocked_range<size_t>& r) {
		for (size_t ci = r.begin(); ci < r.end(); ci++) {
			auto& ct = contacts[ci];
			const ADU::Vecf_3& s0 = tangent_vec.row(ct.vinds[0]);
			const ADU::Vecf_3& s1 = tangent_vec.row(ct.vinds[1]);
			const ADU::Vecf_3& s2 = tangent_vec.row(ct.vinds[2]);
			const ADU::Vecf_3& s3 = tangent_vec.row(ct.vinds[3]);
			if (ct.pair_type == ContactInfo::EE) {
				ct.Sa = s0 * ct.ini_bary(0) + s1 * ct.ini_bary(1);
				ct.Sb = s2 * ct.ini_bary(2) + s3 * ct.ini_bary(3);
			}
			else if (ct.pair_type == ContactInfo::PT) {
				ct.Sa = s0 * ct.ini_bary(0);
				ct.Sb = s1 * ct.ini_bary(1) + s2 * ct.ini_bary(2) + s3 * ct.ini_bary(3);
			}
			else {
				ADU::make_exception("compute_SaSb pair_type = None");
			}
			ct.Sa.normalize();
			ct.Sb.normalize();
			if (ct.Sa.dot(ct.Sb) < 0) ct.Sb *= -1;
			ct.Sm = (ct.Sa + ct.Sb).normalized();
			ct.d = 1 - 2.0_r / 3.14159265359_r * std::acos(ct.Sa.dot(ct.Sb));
		}
		});
	/*for (auto& ct : contacts) {
		const ADU::Vecf_3& s0 = tangent_vec.row(ct.vinds[0]);
		const ADU::Vecf_3& s1 = tangent_vec.row(ct.vinds[1]);
		const ADU::Vecf_3& s2 = tangent_vec.row(ct.vinds[2]);
		const ADU::Vecf_3& s3 = tangent_vec.row(ct.vinds[3]);
		if (ct.pair_type == ContactInfo::EE) {
			ct.Sa = s0 * ct.ini_bary(0) + s1 * ct.ini_bary(1);
			ct.Sb = s2 * ct.ini_bary(2) + s3 * ct.ini_bary(3);
		}
		else if (ct.pair_type == ContactInfo::PT) {
			ct.Sa = s0 * ct.ini_bary(0) ;
			ct.Sb = s1 * ct.ini_bary(1) + s2 * ct.ini_bary(2) + s3 * ct.ini_bary(3);
		}
		else {
			ADU::make_exception("compute_SaSb pair_type = None");
		}
		ct.Sa.normalize();
		ct.Sb.normalize();
	}*/
}



//void ADMMSolverFull_RL_damping::_project_feasible_NNCG(ADU::Matf_X3& p,
//	ProximalQuery::ContactInfoList& contacts,
//	ADU::Real mu, size_t max_GS_iter) 
//{
//	// p: current velocity
//	// notion: r_c lies in contact_info
//	using namespace ADU;
//
//	size_t nContact = contacts.size();
//
//	// warm start
//	for (int ci = 0; ci < nContact; ci++) {
//		const auto& ct = contacts[ci];
//		for (size_t k = 0; k < 4; k++) {
//			size_t j = ct.vinds[k];
//			p.row(j) += Gamma_c[ci](k) * ct.r_c;
//		}
//	}
//
//	Vecf_3 u{};
//	Vecf_3 u_star{};
//	Vecf_3 u_star_new{};
//	Real u_star_N{};
//	Vecf_3 u_star_T{};
//	Real tau{};
//	Real alpha{};
//	x_km1 = p;
//
//	Real beta_cg;
//	if (nContact == 0) return;
//	for (size_t gs_iter = 0; gs_iter < max_GS_iter; gs_iter++) {
//		for (int ci = 0; ci < nContact; ci++) {
//			auto& ct = contacts[ci];
//			const auto& vinds = ct.vinds;
//			u = ct.bary[0] * p.row(vinds[0]) +
//				ct.bary[1] * p.row(vinds[1]) +
//				ct.bary[2] * p.row(vinds[2]) +
//				ct.bary[3] * p.row(vinds[3]);
//
//			u += K_c[ci];
//
//			u_star = u - ct.r_c;
//
//			// project u_star to satisfy coulomb law
//			const auto& normal = ct.normal;
//			u_star_N = normal.dot(u);
//			u_star_T = u_star - u_star_N * normal;
//			if (u_star_N < 0) {
//				tau = u_star_T.norm();
//				alpha = -mu * u_star_N;
//				u_star_N = 0;
//				if (tau <= alpha) {
//					u_star_T = Vecf_3::Zero();
//				}
//				else {
//					u_star_T = (1.0_r - alpha / tau) * u_star_T;
//				}
//			}
//			// update force
//			u_star_new = u_star_N * ct.normal + u_star_T;
//			ct.r_c += u_star_new - u;
//
//			// update P using r_c
//			for (size_t k = 0; k < 4; k++) {
//				size_t j = ct.vinds[k];
//				p.row(j) += Gamma_c[ci](k) * (u_star_new - u);
//			}
//		}
//		
//		// NNCG
//		g_k = -(p - x_km1);
//		g_k_sqn = g_k.squaredNorm();
//		if (g_k_sqn < 1e-5_r) break; // converged
//
//		if (gs_iter == 0) {
//			p_cg = -g_k;
//		}
//		else {
//			beta_cg = g_k_sqn / g_km1_sqn;
//			if (beta_cg > 1.0_r) {
//				p_cg.setZero();
//			}
//			else {
//				p += beta_cg * p_cg;
//				p_cg = beta_cg * p_cg - g_k;
//			}
//		}
//		x_km1 = p; // history
//		g_km1 = g_k; // history
//		g_km1_sqn = g_k_sqn;
//	}
//}


void ADMMSolverFull_RL_damping::find_contact_islands() {
	/*auto& contacts = prox_query->contact_info_list;
	for (auto& csl : v_c_list) {
		csl.clear();
	}
	for (int ci = 0; ci < contacts.size(); ci++) {
		const auto& c = contacts[ci];
		v_c_list[c.vinds[0]].push_back(ci);
		v_c_list[c.vinds[1]].push_back(ci);
		v_c_list[c.vinds[2]].push_back(ci);
		v_c_list[c.vinds[3]].push_back(ci);
	}*/
}


//void ADMMSolverFull_RL_damping::step_with_PBD() {
//	using namespace ADU;
//	Timer timer("ADMMSolverFull::step()");
//
//	//// explicit integrate as initial value
//	//for (int i = 0; i < m_nVert; i++) {
//	//	if (m_pin_inds_set.count(i)) continue;
//	//	if (m_vStatic(i)) continue;
//	//	m_velocities.row(i).y() -= g * m_dt;
//	//}
//
//	Matf_X3 v_0(m_velocities);
//	Matf_X3 x_0(m_vertices);
//
//	// initial value
//	Matf_X3 x_curr(x_0);
//
//	float sdt = 1.0f * m_dt / admm_max_iter;
//
//	for (int pbd_it = 0; pbd_it < admm_max_iter; pbd_it++) {
//		Timer per_iteration_timer("per_iteration");
//		x_0 = x_curr;
//
//		// collision
//		if (m_enable_nodal_obstacle_collision && (pbd_it % collision_detection_interval == 0)) {
//			Timer collision_timer("static_collision_detection");
//			// deactivate all nodal collision constraint
//			for (int ci = m_nodal_collision_constraint_start; ci < m_nodal_collision_constraint_end; ci++) {
//				auto& nodal_coll_ct = std::static_pointer_cast<NodalCollisionConstraint>(m_constraints[ci]);
//				nodal_coll_ct->deactivate();
//			}
//
//			// collision detection
//			CollisionDetection::collision_detection_nodal_obstacle(
//				x_curr, m_obstacles, m_obsContact_infolist);
//
//			// activate nodal collision constraint using contact info
//			for (auto& ctinfo : m_obsContact_infolist) {
//				auto& ftmp = m_vInd_cInd.find(ctinfo->node_ind);
//				if (ftmp == m_vInd_cInd.end()) continue; // may be pin vertices
//				int ctidx = ftmp->second;
//
//				auto& nodal_coll_ct = std::static_pointer_cast<NodalCollisionConstraint>(m_constraints[ctidx]);
//				nodal_coll_ct->activate(ctinfo, x_0.row(nodal_coll_ct->inds[0]));
//			}
//		}
//
//		if (enable_frictional_contact && prox_query && (pbd_it % collision_detection_interval == 0)) {
//			Timer collision_timer("dynamic_collision_detection");
//			//prox_query->proximal_query(x_curr);
//			if (use_CCD) {
//				prox_query->proximal_query_with_CCD(x_0, x_curr);
//			}
//			else {
//				prox_query->proximal_query(x_curr);
//			}
//		}
//
//		for (int i = 0; i < m_nVert; i++) {
//			if (m_pin_inds_set.count(i)) continue;
//			if (m_vStatic(i)) continue;
//			x_curr.row(i) += sdt * v_0.row(i);
//		}
//
//		for (size_t ci = 0; ci < m_constraints.size(); ci++) {
//			const auto& ct = m_constraints[ci];
//			if (ct->type == 2) {
//				//tet
//				//solveVolume(sdt, ct, x_curr, m_M_vec);
//				solve_FEMTetraConstraint(ct, x_curr, m_M_vec, 1e5, 0.35, sdt);
//			}
//			if (ct->type == 4) {
//				solvePin(sdt, ct, x_curr);
//			}
//		}
//		v_0 = (x_curr - x_0) / sdt;
//
//	}
//
//	step_cnt++;
//
//	////std::cout << x_curr;
//	//m_velocities = (x_curr - m_vertices) / m_dt;
//	m_vertices = x_curr;
//	m_velocities = v_0;
//}
//
//#include "constraint/tetrahedral_constraint.h"
//#include "constraint/pin_constraint.h"
//
//void ADMMSolverFull_RL_damping::solveVolume(float sdt, const std::shared_ptr<Constraint> ct, ADU::Matf_X3& x_curr, ADU::Vecf_X& m_vec) {
//	using namespace ADU;
//	auto tetp = std::static_pointer_cast<TetrahedralConstraint>(ct);
//	ADU::Real restV = tetp->volume;
//	int v0 = ct->inds[0];
//	int v1 = ct->inds[1];
//	int v2 = ct->inds[2];
//	int v3 = ct->inds[3];
//	Vecf_3 p0 = x_curr.row(v0);
//	Vecf_3 p1 = x_curr.row(v1);
//	Vecf_3 p2 = x_curr.row(v2);
//	Vecf_3 p3 = x_curr.row(v3);
//
//	Vecf_3 e12 = p1 - p0;
//	Vecf_3 e13 = p2 - p0;
//	Vecf_3 e14 = p3 - p0;
//	Matf_33 B;
//	B.col(0) = e12;
//	B.col(1) = e13;
//	B.col(2) = e14;
//
//	Real volume = B.determinant();
//	Real C = volume - restV * 6.0_r;
//
//	/*Vecf_3 grad0 = (p3 - p1).cross(p2 - p1);
//	Vecf_3 grad1 = (p2 - p0).cross(p3 - p0);
//	Vecf_3 grad2 = (p3 - p0).cross(p1 - p0);
//	Vecf_3 grad3 = (p1 - p0).cross(p2 - p0);*/
//	Vecf_3 grad0 = (p1 - p2).cross(p3 - p2);
//	Vecf_3 grad1 = (p2 - p0).cross(p3 - p0);
//	Vecf_3 grad2 = (p0 - p1).cross(p3 - p1);
//	Vecf_3 grad3 = (p1 - p0).cross(p2 - p0);
//
//	Real w0 = 1.0f / m_vec(v0);
//	Real w1 = 1.0f / m_vec(v1);
//	Real w2 = 1.0f / m_vec(v2);
//	Real w3 = 1.0f / m_vec(v3);
//
//	Real alpha = 1.0f / 1000;
//
//	Real lambda = -C /
//		(w0 * grad0.dot(grad0) + w1 * grad1.dot(grad1) +
//			w2 * grad2.dot(grad2) + w3 * grad3.dot(grad3) + alpha / (sdt * sdt));
//
//	x_curr.row(v0) += lambda * w0 * grad0;
//	x_curr.row(v1) += lambda * w1 * grad1;
//	x_curr.row(v2) += lambda * w2 * grad2;
//	x_curr.row(v3) += lambda * w3 * grad3;
//}
//
//
//
//void computeGreenStrainAndPiolaStressInversion(
//	const ADU::Vecf_3& x1, const ADU::Vecf_3& x2, const ADU::Vecf_3& x3, const ADU::Vecf_3& x4,
//	const ADU::Matf_33& invRestMat,
//	const ADU::Real restVolume,
//	const ADU::Real mu, const ADU::Real lambda, ADU::Matf_33& epsilon, ADU::Matf_33& sigma, ADU::Real& energy)
//{
//	using namespace ADU;
//	// Determine \partial x/\partial m_i
//	Matf_33 F;
//	const Vecf_3 p14 = x2 - x1;
//	const Vecf_3 p24 = x3 - x1;
//	const Vecf_3 p34 = x4 - x1;
//	F.col(0) = p14;
//	F.col(1) = p24;
//	F.col(2) = p34;
//	F *= invRestMat;
//	/*F(0, 0) = p14[0] * invRestMat(0, 0) + p24[0] * invRestMat(1, 0) + p34[0] * invRestMat(2, 0);
//	F(0, 1) = p14[0] * invRestMat(0, 1) + p24[0] * invRestMat(1, 1) + p34[0] * invRestMat(2, 1);
//	F(0, 2) = p14[0] * invRestMat(0, 2) + p24[0] * invRestMat(1, 2) + p34[0] * invRestMat(2, 2);
//
//	F(1, 0) = p14[1] * invRestMat(0, 0) + p24[1] * invRestMat(1, 0) + p34[1] * invRestMat(2, 0);
//	F(1, 1) = p14[1] * invRestMat(0, 1) + p24[1] * invRestMat(1, 1) + p34[1] * invRestMat(2, 1);
//	F(1, 2) = p14[1] * invRestMat(0, 2) + p24[1] * invRestMat(1, 2) + p34[1] * invRestMat(2, 2);
//
//	F(2, 0) = p14[2] * invRestMat(0, 0) + p24[2] * invRestMat(1, 0) + p34[2] * invRestMat(2, 0);
//	F(2, 1) = p14[2] * invRestMat(0, 1) + p24[2] * invRestMat(1, 1) + p34[2] * invRestMat(2, 1);
//	F(2, 2) = p14[2] * invRestMat(0, 2) + p24[2] * invRestMat(1, 2) + p34[2] * invRestMat(2, 2);*/
//
//	Matf_33 U, VT;
//	Vecf_3 hatF;
//	Eigen::JacobiSVD<Matf_33 > svd(F, Eigen::ComputeFullU | Eigen::ComputeFullV);
//	hatF = svd.singularValues();
//	//if (F.determinant() < 0) hatF(2) *= -1.0_r;
//	U = svd.matrixU();
//	VT = svd.matrixV().transpose();
//
//	// Clamp small singular values
//	const Real minXVal = static_cast<Real>(0.577);
//
//	for (unsigned char j = 0; j < 3; j++)
//	{
//		if (hatF[j] < minXVal)
//			hatF[j] = minXVal;
//	}
//
//	// epsilon for hatF
//	ADU::Vecf_3 epsilonHatF(static_cast<Real>(0.5) * (hatF[0] * hatF[0] - static_cast<Real>(1.0)),
//		static_cast<Real>(0.5) * (hatF[1] * hatF[1] - static_cast<Real>(1.0)),
//		static_cast<Real>(0.5) * (hatF[2] * hatF[2] - static_cast<Real>(1.0)));
//
//	const Real trace = epsilonHatF[0] + epsilonHatF[1] + epsilonHatF[2];
//	const Real ltrace = lambda * trace;
//	Vecf_3 sigmaVec = epsilonHatF * 2.0 * mu;
//	sigmaVec[0] += ltrace;
//	sigmaVec[1] += ltrace;
//	sigmaVec[2] += ltrace;
//	sigmaVec[0] = hatF[0] * sigmaVec[0];
//	sigmaVec[1] = hatF[1] * sigmaVec[1];
//	sigmaVec[2] = hatF[2] * sigmaVec[2];
//
//	Matf_33 sigmaDiag, epsDiag;
//
//	sigmaDiag.row(0) = Vecf_3(sigmaVec[0], 0.0, 0.0);
//	sigmaDiag.row(1) = Vecf_3(0.0, sigmaVec[1], 0.0);
//	sigmaDiag.row(2) = Vecf_3(0.0, 0.0, sigmaVec[2]);
//
//	epsDiag.row(0) = Vecf_3(epsilonHatF[0], 0.0, 0.0);
//	epsDiag.row(1) = Vecf_3(0.0, epsilonHatF[1], 0.0);
//	epsDiag.row(2) = Vecf_3(0.0, 0.0, epsilonHatF[2]);
//
//	epsilon = U * epsDiag * VT;
//	sigma = U * sigmaDiag * VT;
//
//	Real psi = 0.0;
//	for (unsigned char j = 0; j < 3; j++)
//		for (unsigned char k = 0; k < 3; k++)
//			psi += epsilon(j, k) * epsilon(j, k);
//	psi = mu * psi + static_cast<Real>(0.5) * lambda * trace * trace;
//	energy = restVolume * psi;
//}
//
//void computeGradCGreen(ADU::Real restVolume, const ADU::Matf_33& invRestMat, const ADU::Matf_33& sigma, ADU::Vecf_3* J)
//{
//	ADU::Matf_33 H;
//	ADU::Matf_33 T;
//	T = invRestMat.transpose();
//	H = sigma * T * restVolume;
//
//	J[0][0] = H(0, 0);
//	J[1][0] = H(0, 1);
//	J[2][0] = H(0, 2);
//
//	J[0][1] = H(1, 0);
//	J[1][1] = H(1, 1);
//	J[2][1] = H(1, 2);
//
//	J[0][2] = H(2, 0);
//	J[1][2] = H(2, 1);
//	J[2][2] = H(2, 2);
//
//	J[3] = -J[0] - J[1] - J[2];
//}
//
//
//bool ADMMSolverFull_RL_damping::solve_FEMTetraConstraint(
//	const std::shared_ptr<Constraint> ct, ADU::Matf_X3& x_curr, ADU::Vecf_X& m_vec,
//	const ADU::Real youngsModulus,
//	const ADU::Real poissonRatio,
//	const ADU::Real dt
//	//ADU::Real& multiplier
//)
//{
//	using namespace ADU;
//	auto tetp = std::static_pointer_cast<TetrahedralConstraint>(ct);
//	int v0 = ct->inds[0];
//	int v1 = ct->inds[1];
//	int v2 = ct->inds[2];
//	int v3 = ct->inds[3];
//	Vecf_3 p0 = x_curr.row(v0);
//	Vecf_3 p1 = x_curr.row(v1);
//	Vecf_3 p2 = x_curr.row(v2);
//	Vecf_3 p3 = x_curr.row(v3);
//
//	Real invMass0 = 1.0f / m_vec(v0);
//	Real invMass1 = 1.0f / m_vec(v1);
//	Real invMass2 = 1.0f / m_vec(v2);
//	Real invMass3 = 1.0f / m_vec(v3);
//
//	Real restVolume = tetp->volume;
//	auto& invRestMat = tetp->Binv;
//
//	if (youngsModulus <= 0.0)
//		return true;
//
//	if (poissonRatio < 0.0 || poissonRatio > 0.49)
//		return false;
//
//	Vecf_3 corr0;
//	Vecf_3 corr1;
//	Vecf_3 corr2;
//	Vecf_3 corr3;
//
//	Vecf_3 gradU_[4];
//	Matf_33 epsilon, sigma;
//	Real volume = (p1 - p0).cross(p2 - p0).dot(p3 - p0) / static_cast<Real>(6.0);
//
//	// compute the Lame coefficients mu and lambda divided by Young's modulus E
//	// since we use Young's modulus as compliance factor alpha = 1/E.
//	Real mu_ = 1.0 / static_cast<Real>(2.0) / (static_cast<Real>(1.0) + poissonRatio);
//	Real lambda_ = 1.0 * poissonRatio / (static_cast<Real>(1.0) + poissonRatio) / (static_cast<Real>(1.0) - static_cast<Real>(2.0) * poissonRatio);
//
//	// compute value U' which is the potential energy of the elastic solid U divided by Young's modulus E
//	// U = E * U'
//	Real U_ = 0.0;
//
//	computeGreenStrainAndPiolaStressInversion(p0, p1, p2, p3, invRestMat, restVolume, mu_, lambda_, epsilon, sigma, U_);
//	computeGradCGreen(restVolume, invRestMat, sigma, gradU_);
//
//	// By choosing the constraint function as sqrt(2 U'), the potential energy used in XPBD: 
//	// U = 0.5 * alpha^-1 * C^2
//	// gives us exactly the required potential energy of the elastic solid. 
//	const Real C = sqrt(2.0 * U_);
//
//	Real sum_normGradU_ =
//		invMass0 * gradU_[0].squaredNorm() +
//		invMass1 * gradU_[1].squaredNorm() +
//		invMass2 * gradU_[2].squaredNorm() +
//		invMass3 * gradU_[3].squaredNorm();
//
//	Real alpha = static_cast<Real>(1.0) / (youngsModulus * dt * dt);
//	// Note that grad C = 1/C grad U'
//	sum_normGradU_ += C * C * alpha;
//
//	if (sum_normGradU_ < 1e-6)
//		return false;
//
//	// compute scaling factor
//	const Real s = (C * C + C) / sum_normGradU_;
//
//	corr0 = -s * invMass0 * gradU_[0];
//	corr1 = -s * invMass1 * gradU_[1];
//	corr2 = -s * invMass2 * gradU_[2];
//	corr3 = -s * invMass3 * gradU_[3];
//
//	x_curr.row(v0) += corr0;
//	x_curr.row(v1) += corr1;
//	x_curr.row(v2) += corr2;
//	x_curr.row(v3) += corr3;
//
//	return true;
//}
//
//void ADMMSolverFull_RL_damping::solvePin(float sdt, const std::shared_ptr<Constraint> ct, ADU::Matf_X3& x_curr) {
//	using namespace ADU;
//	auto tetp = std::static_pointer_cast<PinConstraint>(ct);
//	int vi = tetp->inds[0];
//	x_curr.row(vi) = tetp->pin_poistion;
//}



//ADU::Matf_X3 ADMMSolverFull_RL_damping::get_SaSb_mean() {
//	ADU::Matf_X3 S_vecs;
//	S_vecs.resize(prox_query->contact_info_list.size(), 3);
//	S_vecs.setZero();
//
//	auto& contacts = prox_query->contact_info_list;
//	for (int ci = 0; ci < contacts.size(); ci++) {
//		auto& ct = contacts[ci];
//		S_vecs.row(ci) = (ct.Sa + ct.Sb) / 2;
//	}
//	return S_vecs;
//
//}