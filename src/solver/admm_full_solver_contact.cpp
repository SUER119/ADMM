#include "solver/admm_full_solver.h"
#include "mutils/timer.h"

#include <Eigen/SparseCore>
#include <Eigen/SparseCholesky>
#include <unsupported/Eigen/SparseExtra>

#include <tbb/parallel_for.h>
#include <mutex>
#include <memory>
#include <random>


void ADMMSolverFull_Contact::precompute() {
	using namespace ADU;

	printf("triggered_precompute ADMMSolverFull_RL_damping\n");

	// construct global matrix
	if (m_constraints.size() == 0) {
		throw std::runtime_error("ADMMSolver::init Error: empty constraints");
	}
	int m = m_constraints.size();

	m_M = SpMatf(m_nVert, m_nVert);
	TripList M_trips;
	for (int vi = 0; vi < m_nVert; vi++) {
		M_trips.emplace_back(vi, vi, m_M_vec(vi));
	}
	m_M.setFromTriplets(M_trips.begin(), M_trips.end());

	// elastic 
	m_dt2DTWeTWeD = SpMatf(m_nVert, m_nVert);
	m_dt2DTWeTWe = SpMatf(m_nVert, m_nCDim);
	m_D = SpMatf(m_nCDim, m_nVert);
	m_W_e = SpMatf(m_nCDim, m_nCDim);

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

	m_dt2DTWeTWe = m_dt2 * m_D.transpose() * m_W_e.transpose() * m_W_e;
	m_dt2DTWeTWeD = m_dt2DTWeTWe * m_D;

	// damping
	m_Damp_Mat = SpMatf(m_nVert, m_nVert); // h * k * D_r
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
	SpMatf Wd(m_nCDim, m_nCDim);
	SpMatf Dd(m_nCDim, m_nVert);
	Wd.setFromTriplets(We_d_trips.begin(), We_d_trips.end());
	Dd.setFromTriplets(D_d_trips.begin(), D_d_trips.end());
	m_Damp_Mat = m_dt * (damp_k_L * Dd.transpose() * Wd * Dd + damp_k_M * m_M);

	printf("%f\n", m_dt);

	// frictional contact
	m_dt2Wc = SpMatf(m_nVert, m_nVert);
	m_W_c = SpMatf(m_nVert, m_nVert);
	if (enable_frictional_contact) {
		TripList Wc_trips;
		for (int i = 0; i < m_nVert; i++) {
			//Wc_trips.emplace_back(i, i, contact_w);
			Wc_trips.emplace_back(i, i, contact_w_list(i));
		}
		m_W_c.setFromTriplets(Wc_trips.begin(), Wc_trips.end());
		m_dt2Wc = m_dt2 * m_W_c;
	}
	else {
		m_dt2Wc.setZero();
	}

	m_A = SpMatf(m_nVert, m_nVert);
	m_A = m_M + m_dt2DTWeTWeD + m_dt2Wc;
	m_I = SpMatf(m_nVert, m_nVert);
	m_I.setIdentity();

	m_A_damp = m_A + m_Damp_Mat;
	//m_A_damp = (1.0_r + damp_k * m_dt_inv) * m_A;
	//m_A_damp = m_A + damp_k * m_dt_inv * m_I;

	m_LLT_solver = std::make_unique<SolverT>();
	m_LLT_solver->compute(m_A_damp);
	m_LLT_solver_ct = std::make_unique<SolverT>();
	m_LLT_solver_ct->compute(m_dt2Wc + m_M);
	if (m_LLT_solver->info() != Eigen::Success) {
		ADU::make_exception("ADMMSolver::init LLT failed");
	}
	/*m_Pardiso_LLT_solver = std::make_unique<Eigen::PardisoLDLT<Eigen::SparseMatrix<ADU::Real>>>();
	m_Pardiso_LLT_solver->compute(m_A_damp);
	if (m_Pardiso_LLT_solver->info() != Eigen::Success) {
		printf("error LLT pardiso\n");
		exit(-1);
	}*/

	m_Ue = Matf_X3(m_nCDim, 3);
	m_Ue.setZero();
	m_Uc = Matf_X3(m_nVert, 3);
	m_Uc.setZero();

	if (enable_frictional_contact && prox_query) {
		Gamma_c.reserve(prox_query->max_collision_num);
		x_km1_c.resize(m_nVert, 3);
		g_km1_c.resize(m_nVert, 3);
		g_k_c.resize(m_nVert, 3);
		p_cg_c.resize(m_nVert, 3);
	}

	// build sparse mat
	saveMarket(m_A, "A");
	saveMarket(m_A_damp, "A_damp");
}

void ADMMSolverFull_Contact::step() {
	using namespace ADU;
	Timer timer("ADMMSolverFull::step()");

	// for contact stabilization
	epsilon = 1.0_r / (m_dt2 * kappa + m_dt * beta);
	gamma = m_dt * kappa / (m_dt * kappa + beta);

	// explicit integrate as initial value
	for (int i = 0; i < m_nVert; i++) {
		if (m_pin_inds_set.count(i)) continue;
		m_velocities.row(i).y() -= g * m_dt;
	}

	Matf_X3 x_0(m_vertices);
	Matf_X3 v_0(m_velocities);
	Matf_X3 x_tilde = x_0 + m_dt * v_0;
	Matf_X3 M_x_tilde = m_M * x_tilde;
	Matf_X3 b = Matf_X3(m_nVert, 3);
	b.setZero();

	// initial value
	Matf_X3 x_curr(x_tilde);
	Matf_X3 z(m_nCDim, 3);
	z.setZero();
	Matf_X3 DX(m_nCDim, 3);
	DX.setZero();

	Matf_X3 b_ini = m_Damp_Mat * x_0;

	Matf_X3 p(m_nVert, 3);
	p = v_0; // (x_curr - x_0) / m_dt

	if (!warmstart_Ue) { m_Ue.setZero(); }
	if (!warmstart_Uc) { m_Uc.setZero(); }

	if (enable_frictional_contact) {}

	for (int admm_it = 0; admm_it < admm_max_iter; admm_it++) {
		Timer per_iteration_timer("per_iteration");

		bool re_contact = false;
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
			prox_query->proximal_query(x_curr);
			need_recompute_Scc = true;
			re_contact = true;
			find_contact_islands(); // TODO
			if (coloring_parallel_contact)
			{
				sequential_greedy_coloring(prox_query->contact_info_list, color_use_random);
			}
		}

		{ // elastic
			Timer local_project_timer("elastic_local");
			// local
			DX = m_D * x_curr;
			z = DX + m_Ue;

			if (parallel) {
				tbb::task_arena ta(32);
				ta.execute([&] {
					tbb::parallel_for(tbb::blocked_range<size_t>(0, m_constraints.size() - m_nVert), [&](tbb::blocked_range<size_t> r) {
						for (size_t ci = r.begin(); ci < r.end(); ci++) {
							const auto& ct = m_constraints[ci];
							int cdim = ct->dim;
							Matf_XX zi = z.block(ct->start_row, 0, cdim, 3);
							ct->prox(zi);
							z.block(ct->start_row, 0, cdim, 3) = zi;
						}
						}, tbb::affinity_partitioner{});
					});
				ta.execute([&] {
					tbb::parallel_for(tbb::blocked_range<size_t>(m_constraints.size() - m_nVert, m_constraints.size()), [&](tbb::blocked_range<size_t> r) {
						for (size_t ci = r.begin(); ci < r.end(); ci++) {
							const auto& ct = m_constraints[ci];
							int cdim = ct->dim;
							Matf_XX zi = z.block(ct->start_row, 0, cdim, 3);
							ct->prox(zi);
							z.block(ct->start_row, 0, cdim, 3) = zi;
						}
						}, tbb::static_partitioner{});
					});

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
			// lagrangian
			m_Ue += DX - z;
		}

		if (enable_frictional_contact)
		{ // frictional contact
			Timer local_project_timer("contact_local");

			p = (x_curr - x_0 + m_Uc) * m_dt_inv; // p as start velocity 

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
			// lagrangian
			m_Uc += x_curr - x_0 - p * m_dt;
		}

		{
			Timer local_project_timer("global_propogation");

			// global
			b = M_x_tilde + m_dt2DTWeTWe * (z - m_Ue);
			// friction
			if (enable_frictional_contact) {
				b += m_dt2Wc * (m_dt * p + x_0 - m_Uc);
			}
			// damp
			b += b_ini;
			//b += damp_k * m_dt_inv * m_A * x_0;
			//b += damp_k * m_dt_inv * m_I * x_0;

			//x_curr = m_LLT_solver->solve(b);
			if (parallel) {
				tbb::parallel_for((size_t)0, (size_t)3, [&](size_t coli) {
					x_curr.col(coli) = m_LLT_solver->solve(b.col(coli));
					}, tbb::static_partitioner{});
				//x_curr = m_Pardiso_LLT_solver->solve(b);
			}
			else {
				x_curr = m_LLT_solver->solve(b);
			}

			if (re_contact) {
				/*b = M_x_tilde + m_dt2Wc * (m_dt * p + x_0 - m_Uc);
				tbb::parallel_for((size_t)0, (size_t)3, [&](size_t coli) {
					x_curr.col(coli) = m_LLT_solver_ct->solve(b.col(coli));
					}, tbb::static_partitioner{});*/
			}
		}
	}

	//std::cout << x_curr;
	m_velocities = (x_curr - m_vertices) / m_dt;
	m_vertices = x_curr;

}

