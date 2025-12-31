// dreprecated
//#include "solver/admm_full_solver.h"
//#include "mutils/timer.h"
//
//#include <Eigen/SparseCore>
//#include <Eigen/SparseCholesky>
//#include <unsupported/Eigen/SparseExtra>
//
//#include <tbb/parallel_for.h>
//#include <mutex>
//#include <memory>
//#include <random>
//
//void ADMMSolverFull_ZXU::step() {
//	using namespace ADU;
//	Timer timer("ADMMSolverFull::step()");
//
//	// for contact stabilization
//	epsilon = 1.0_r / (m_dt2 * kappa + m_dt * beta);
//	gamma = m_dt * kappa / (m_dt * kappa + beta);
//
//	// explicit integrate as initial value
//	for (int i = 0; i < m_nVert; i++) {
//		if (m_pin_inds_set.count(i)) continue;
//		m_velocities.row(i).y() -= g * m_dt;
//	}
//
//	Matf_X3 x_0(m_vertices);
//	Matf_X3 v_0(m_velocities);
//	Matf_X3 x_tilde = x_0 + m_dt * v_0;
//	Matf_X3 M_x_tilde = m_M * x_tilde;
//	Matf_X3 b = Matf_X3(m_nVert, 3);
//	b.setZero();
//
//	// initial value
//	Matf_X3 x_curr(x_tilde);
//	Matf_X3 z(m_nCDim, 3);
//	z.setZero();
//	Matf_X3 DX(m_nCDim, 3);
//	DX.setZero();
//
//
//	Matf_X3 p(m_nVert, 3);
//	p = v_0; // (x_curr - x_0) / m_dt
//
//	if (!warmstart_Ue) { m_Ue.setZero(); }
//	if (!warmstart_Uc) { m_Uc.setZero(); }
//
//	if (enable_frictional_contact) {}
//
//	for (int admm_it = 0; admm_it < admm_max_iter; admm_it++) {
//		Timer per_iteration_timer("per_iteration");
//
//		// collision
//		if (m_enable_nodal_obstacle_collision && (admm_it % collision_detection_interval == 0)) {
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
//				nodal_coll_ct->activate(ctinfo);
//			}
//		}
//
//		if (enable_frictional_contact && prox_query && (admm_it % collision_detection_interval == 0)) {
//			Timer collision_timer("dynamic_collision_detection");
//			prox_query->proximal_query(x_curr);
//			need_recompute_Scc = true;
//			if (coloring_parallel_contact)
//			{
//				sequential_greedy_coloring(prox_query->contact_info_list, color_use_random);
//			}
//		}
//
//		{ // elastic
//			Timer local_project_timer("elastic_local");
//			// local
//			DX = m_D * x_curr;
//			z = DX + m_Ue;
//
//			if (parallel) {
//				tbb::task_arena ta(16);
//				ta.execute([&] {
//					tbb::parallel_for(tbb::blocked_range<size_t>(0, m_constraints.size()), [&](tbb::blocked_range<size_t> r) {
//						for (size_t ci = r.begin(); ci < r.end(); ci++) {
//							const auto& ct = m_constraints[ci];
//							int cdim = ct->dim;
//							Matf_XX zi = z.block(ct->start_row, 0, cdim, 3);
//							ct->prox(zi);
//							z.block(ct->start_row, 0, cdim, 3) = zi;
//						}
//						}, tbb::affinity_partitioner{});
//					});
//			}
//			else {
//				int cdim{};
//				for (int ci = 0; ci < m_constraints.size(); ci++) {
//					const auto& ct = m_constraints[ci];
//
//					cdim = ct->dim;
//					Matf_XX zi = z.block(ct->start_row, 0, cdim, 3);
//					ct->prox(zi);
//					z.block(ct->start_row, 0, cdim, 3) = zi;
//				}
//			}
//			
//		}
//
//		if (enable_frictional_contact)
//		{ // frictional contact
//			Timer local_project_timer("contact_local");
//
//			p = (x_curr - x_0 + m_Uc) * m_dt_inv; // p as start velocity 
//
//			if (need_recompute_Scc) {
//				auto& contacts = prox_query->contact_info_list;
//				size_t nContact = contacts.size();
//
//				Gamma_c.resize(nContact, Vecf_4::Zero());
//				K_c.resize(nContact, Vecf_3::Zero());
//				Real w_inv = 1.0_r / contact_w;
//				//Real Sc_W{};
//				Real Sc{};
//				for (int ci = 0; ci < nContact; ci++) {
//					const auto& ct = contacts[ci];
//					// TODO: only correct when w_j is all the same
//					/* Sc_W = ct.bary.squaredNorm() + epsilon;
//					 Gamma_c[ci] = ct.bary / Sc_W;*/
//					Sc = epsilon;
//					for (int i = 0; i < 4; i++) {
//						Sc += ct.bary[i] * ct.bary[i] * contact_w_inv_list(ct.vinds[i]);
//					}
//					for (int i = 0; i < 4; i++) {
//						Gamma_c[ci](i) = ct.bary[i] / (Sc * contact_w_list(ct.vinds[i]));
//					}
//					if (ADMM_VERBOSE) {
//						printf("Gamma_c[%d]: %f %f %f %f\n", ci,
//							Gamma_c[ci](0), Gamma_c[ci](1), Gamma_c[ci](2), Gamma_c[ci](3));
//					}
//					// precompute k
//					// k_c = 1 / dt * h_cN * n
//					K_c[ci] = this->m_dt_inv * ct.h_cN * ct.normal * gamma;
//				}
//				need_recompute_Scc = false;
//			}
//
//			// project p into feasible set
//			project_feasible(p, prox_query->contact_info_list, this->mu, gs_max_iter);
//
//			if (ADMM_VERBOSE) {
//				std::cout << "x_curr - x_0 - p * m_dt: \n";
//				std::cout << x_curr - x_0 - p * m_dt << "\n";
//			}
//		}
//
//		{
//			Timer local_project_timer("global_propogation");
//
//			// global
//			b = M_x_tilde + m_dt2DTWeTWe * (z - m_Ue);
//			if (enable_frictional_contact) {
//				b += m_dt2Wc * (m_dt * p + x_0 - m_Uc);
//			}
//
//			//x_curr = m_LLT_solver->solve(b);
//			if (parallel) {
//				tbb::parallel_for((size_t)0, (size_t)3, [&](size_t coli) {
//					x_curr.col(coli) = m_LLT_solver->solve(b.col(coli));
//					}, tbb::static_partitioner{});
//			}
//			else {
//				x_curr = m_LLT_solver->solve(b);
//			}
//		}
//
//		// lagrangian
//		m_Ue += DX - z;
//		m_Uc += x_curr - x_0 - p * m_dt;
//
//	}
//
//	m_velocities = (x_curr - m_vertices) / m_dt * 0.99_r;
//	m_vertices = x_curr;
//
//}