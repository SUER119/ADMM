#include "solver/admm_full_solver.h"
#include "mutils/timer.h"

#include <Eigen/SparseCore>
#include <Eigen/SparseCholesky>
#include <unsupported/Eigen/SparseExtra>

#include <tbb/parallel_for.h>
#include <mutex>
#include <memory>
#include <random>


void ADMMSolverFull_Jacobi::precompute() {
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
		Gamma_c_aux.reserve(prox_query->max_collision_num);
		Gamma_i.resize(m_nVert);
		involved_cid.resize(m_nVert);
		for (int vi = 0; vi < m_nVert; vi++) {
			Gamma_i[vi].reserve(70);
			involved_cid[vi].reserve(70);
		}
		delta_u.reserve(prox_query->max_collision_num);
		vi_ct_nums.resize(m_nVert, 0);
	}

	p_km1.resize(m_nVert, 3);
	dp_kp1.resize(m_nVert, 3);

	// build sparse mat
	saveMarket(m_A, "A");
	saveMarket(m_A_damp, "A_damp");
}


void ADMMSolverFull_Jacobi::step() {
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
		}
	}

	//std::cout << x_curr;
	m_velocities = (x_curr - m_vertices) / m_dt;
	m_vertices = x_curr;

	//// test prox
	//if (prox_query && enable_frictional_contact) {
	//	prox_query->proximal_query(m_vertices);
	//}
}


void ADMMSolverFull_Jacobi::compute_Scc() {
	using namespace ADU;
	auto& contacts = prox_query->contact_info_list;
	size_t nContact = contacts.size();

	for (int vi = 0; vi < m_nVert; vi++) {
		Gamma_i[vi].clear();
		involved_cid[vi].clear();
	}
	Gamma_c.resize(nContact);
	Gamma_c_aux.resize(nContact);
	std::fill(Gamma_c.begin(), Gamma_c.end(), Vecf_4::Zero());
	K_c.resize(nContact);
	std::fill(K_c.begin(), K_c.end(), Vecf_3::Zero());
	delta_u.resize(nContact);
	std::fill(vi_ct_nums.begin(), vi_ct_nums.end(), 0);

	//printf("nc: %d\n", nContact);
	for (int ci = 0; ci < nContact; ci++) {
		const auto& c = contacts[ci];
		vi_ct_nums[c.vinds[0]]++;
		vi_ct_nums[c.vinds[1]]++;
		vi_ct_nums[c.vinds[2]]++;
		vi_ct_nums[c.vinds[3]]++;
	}

	/*for (int vi = 0; vi < m_nVert; vi++) {
		printf("%d ", vi_ct_nums[vi]);
	}
	printf("\n");*/
	
	//Real Sc_W{};
	
	tbb::parallel_for(tbb::blocked_range<size_t>(0, nContact), [&](tbb::blocked_range<size_t> r) {
		Real Sc{};
		Real Sc_0{};
		for (size_t ci = r.begin(); ci < r.end(); ci++) {
			const auto& ct = contacts[ci];
			// TODO: only correct when w_j is all the same
			/*Sc_W = ct.bary.squaredNorm() + epsilon;
			Gamma_c[ci] = ct.bary / Sc_W;*/
			Sc = epsilon;
			Sc_0 = epsilon;
			for (int i = 0; i < 4; i++) {
				size_t vi = ct.vinds[i];
				Sc += ct.bary[i] * ct.bary[i] * contact_w_inv_list(vi) * vi_ct_nums[vi];
				Sc_0 += ct.bary[i] * ct.bary[i] * contact_w_inv_list(vi) ;
			}
			//printf("(%f, %f) ", Sc, Sc_0);
			for (int i = 0; i < 4; i++) {
				size_t vi = ct.vinds[i];
				involved_cid[vi].push_back(ci);
				Gamma_i[vi].emplace_back(ct.bary[i] / (Sc * contact_w_list(vi)));
				Gamma_c[ci](i) = ct.bary[i] / (Sc * contact_w_list(vi));
				Gamma_c_aux[ci](i) = ct.bary[i] / (Sc_0 * contact_w_list(vi));
			}

			// precompute k
			// k_c = 1 / dt * h_cN * n
			K_c[ci] = this->m_dt_inv * ct.h_cN * ct.normal * gamma;
		}
		});
	//for (int ci = 0; ci < nContact; ci++) {
	//	const auto& ct = contacts[ci];
	//	// TODO: only correct when w_j is all the same
	//	/*Sc_W = ct.bary.squaredNorm() + epsilon;
	//	Gamma_c[ci] = ct.bary / Sc_W;*/
	//	Sc = epsilon;
	//	//Sc_0 = epsilon;
	//	for (int i = 0; i < 4; i++) {
	//		size_t vi = ct.vinds[i];
	//		Sc += ct.bary[i] * ct.bary[i] * contact_w_inv_list(vi) * vi_ct_nums[vi];
	//		//Sc_0 += ct.bary[i] * ct.bary[i] * contact_w_inv_list(vi) ;
	//	}
	//	//printf("(%f, %f) ", Sc, Sc_0);
	//	for (int i = 0; i < 4; i++) {
	//		size_t vi = ct.vinds[i];
	//		involved_cid[vi].push_back(ci);
	//		Gamma_i[vi].emplace_back(ct.bary[i] / (Sc * contact_w_list(vi)));
	//		Gamma_c[ci](i) = ct.bary[i] / (Sc * contact_w_list(vi));
	//	}
	//	
	//	if (ADMM_VERBOSE) {
	//		printf("Gamma_c[%d]: %f %f %f %f\n", ci,
	//			Gamma_c[ci](0), Gamma_c[ci](1), Gamma_c[ci](2), Gamma_c[ci](3));
	//	}
	//	// precompute k
	//	// k_c = 1 / dt * h_cN * n
	//	K_c[ci] = this->m_dt_inv * ct.h_cN * ct.normal * gamma;
	//}
	//if (nContact) printf("\n");
}

void ADMMSolverFull_Jacobi::project_feasible(ADU::Matf_X3& p,
	ProximalQuery::ContactInfoList& contacts,
	ADU::Real mu, size_t max_jacobi_iter) 
{
	if (use_chebyshev) {
		_project_feasible_chebyshev(p, contacts, mu, max_jacobi_iter);
	}
	else {
		_project_feasible_plain(p, contacts, mu, max_jacobi_iter);
	}
}

void ADMMSolverFull_Jacobi::_project_feasible_plain(ADU::Matf_X3& p,
	ProximalQuery::ContactInfoList& contacts,
	ADU::Real mu, size_t max_jacobi_iter) 
{
	// p: current velocity
		// notion: r_c lies in contact_info
	using namespace ADU;

	size_t nContact = contacts.size();

	for (int ci = 0; ci < nContact; ci++) {
		const auto& ct = contacts[ci];
		for (size_t k = 0; k < 4; k++) {
			size_t j = ct.vinds[k];
			p.row(j) += Gamma_c[ci](k) * ct.r_c;
		}
	}
	
	for (size_t gs_iter = 0; gs_iter < max_jacobi_iter; gs_iter++) {
		// stage 1: compute delta_u
		tbb::parallel_for(tbb::blocked_range<size_t>(0, nContact), [&](tbb::blocked_range<size_t> r) {
			Vecf_3 u{};
			Vecf_3 u_star{};
			Vecf_3 u_star_new{};
			Real u_star_N{};
			Vecf_3 u_star_T{};
			Real tau{};
			Real alpha{};
			for (size_t ci = r.begin(); ci < r.end(); ci++) {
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
				u_star_N = normal.dot(u);
				u_star_T = u_star - u_star_N * normal;
				if (u_star_N < 0) {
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
				// update force
				u_star_new = u_star_N * ct.normal + u_star_T;
				delta_u[ci] = u_star_new - u;
				ct.r_c += delta_u[ci];
			}
			});

		// stage 2: update(report) p using delta_u in parallel
		// TODO: ERROR

		tbb::parallel_for(tbb::blocked_range<size_t>(0, m_nVert), [&](tbb::blocked_range<size_t> r) {
			ADU::Vecf_3 delta_pi{};
			for (size_t vi = r.begin(); vi < r.end(); vi++) {
				delta_pi = ADU::Vecf_3::Zero();
				const auto& vcids = involved_cid[vi];
				for (int cidx = 0; cidx < vcids.size(); cidx++) {
					int cid = vcids[cidx];
					delta_pi += delta_u[cid] * Gamma_i[vi][cidx];
				}
				p.row(vi) += delta_pi;
			}
			});
	}

	//Vecf_3 u{};
	//Vecf_3 u_star{};
	//Vecf_3 u_star_new{};
	//Real u_star_N{};
	//Vecf_3 u_star_T{};
	//Real tau{};
	//Real alpha{};
	//for (int ci = 0; ci < nContact; ci++) {
	//	auto& ct = contacts[ci];
	//	const auto& vinds = ct.vinds;
	//	u = ct.bary[0] * p.row(vinds[0]) +
	//		ct.bary[1] * p.row(vinds[1]) +
	//		ct.bary[2] * p.row(vinds[2]) +
	//		ct.bary[3] * p.row(vinds[3]);

	//	u += K_c[ci];

	//	u_star = u - ct.r_c;

	//	// project u_star to satisfy coulomb law
	//	const auto& normal = ct.normal;
	//	u_star_N = normal.dot(u);
	//	u_star_T = u_star - u_star_N * normal;
	//	if (u_star_N < 0) {
	//		tau = u_star_T.norm();
	//		alpha = -mu * u_star_N;
	//		u_star_N = 0;
	//		if (tau <= alpha) {
	//			u_star_T = Vecf_3::Zero();
	//		}
	//		else {
	//			u_star_T = (1.0_r - alpha / tau) * u_star_T;
	//		}
	//	}
	//	// update force
	//	u_star_new = u_star_N * ct.normal + u_star_T;
	//	ct.r_c += u_star_new - u;

	//	// update P using r_c
	//	for (size_t k = 0; k < 4; k++) {
	//		size_t j = ct.vinds[k];
	//		p.row(j) += Gamma_c_aux[ci](k) * (u_star_new - u);
	//	}
	//}

	//if (ADMM_VERBOSE) {
	//	printf("--------------------------------\n");
	//	printf("r_c:\n");
	//	for (int ci = 0; ci < nContact; ci++) {
	//		const auto& ct = contacts[ci];
	//		printf("%f %f %f\n", ct.r_c.x(), ct.r_c.y(), ct.r_c.z());
	//	}
	//}
}


void ADMMSolverFull_Jacobi::_project_feasible_chebyshev(ADU::Matf_X3& p,
	ProximalQuery::ContactInfoList& contacts,
	ADU::Real mu, size_t max_jacobi_iter) 
{
	// p: current velocity
		// notion: r_c lies in contact_info
	using namespace ADU;

	Real gamma_cbv = 1.0_r;
	Real rho_cbv = 0.2_r;
	Real rho_cbv2 = rho_cbv * rho_cbv;
	Real w_cbv = 1.0_r;

	size_t nContact = contacts.size();

	for (int ci = 0; ci < nContact; ci++) {
		const auto& ct = contacts[ci];
		for (size_t k = 0; k < 4; k++) {
			size_t j = ct.vinds[k];
			p.row(j) += Gamma_c[ci](k) * ct.r_c;
		}
	}

	for (size_t gs_iter = 0; gs_iter < max_jacobi_iter; gs_iter++) {
		// stage 1: compute delta_u
		tbb::parallel_for(tbb::blocked_range<size_t>(0, nContact), [&](tbb::blocked_range<size_t> r) {
			Vecf_3 u{};
			Vecf_3 u_star{};
			Vecf_3 u_star_new{};
			Real u_star_N{};
			Vecf_3 u_star_T{};
			Real tau{};
			Real alpha{};
			for (size_t ci = r.begin(); ci < r.end(); ci++) {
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
				u_star_N = normal.dot(u);
				u_star_T = u_star - u_star_N * normal;
				if (u_star_N < 0) {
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
				// update force
				u_star_new = u_star_N * ct.normal + u_star_T;
				delta_u[ci] = u_star_new - u;
				ct.r_c += delta_u[ci];
			}
			});

		// stage 2: update(report) p using delta_u in parallel
		tbb::parallel_for(tbb::blocked_range<size_t>(0, m_nVert), [&](tbb::blocked_range<size_t> r) {
			ADU::Vecf_3 delta_pi{};
			for (size_t vi = r.begin(); vi < r.end(); vi++) {
				delta_pi = ADU::Vecf_3::Zero();
				const auto& vcids = involved_cid[vi];
				for (int cidx = 0; cidx < vcids.size(); cidx++) {
					int cid = vcids[cidx];
					delta_pi += delta_u[cid] * Gamma_i[vi][cidx];
				}
				//p.row(vi) += delta_pi;
				dp_kp1.row(vi) = delta_pi;
			}
			});

		// stage 3: chebyshev acc

		/*p += dp_kp1;
		continue;*/

		if (gs_iter == 0) {
			w_cbv = 1.0_r;
		}
		else if (gs_iter == 1) {
			w_cbv = 2.0_r / (2.0_r - rho_cbv2);
		}
		else {
			w_cbv = 4.0_r / (4.0_r - rho_cbv2 * w_cbv);
		}

		// update history
		// p_k = current p
		if (gs_iter == 0) {
			//p_km1 
		}
		else {
			p_km1 = p;
		}

		// update P_k+1
		if (gs_iter == 0) {
			p = w_cbv * (gamma_cbv * dp_kp1 + p);
		}
		else {
			p = w_cbv * (gamma_cbv * dp_kp1 + p) + (1 - w_cbv) * p_km1;
		}


	}
}