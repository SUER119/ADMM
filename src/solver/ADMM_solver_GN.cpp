#include "solver/admm_full_solver.h"
#include "mutils/timer.h"
#include "mutils/common_types.h"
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


namespace GaussNewton {

	ADU::Vecf_X flatten(const ADU::Matf_X3& mat) {
		ADU::Vecf_X res(mat.rows() * mat.cols());

		for (int i = 0; i < mat.rows(); i++) {
			res(i * 3 + 0) = mat(i, 0);
			res(i * 3 + 1) = mat(i, 1);
			res(i * 3 + 2) = mat(i, 2);
		}

		return res;
	}

	ADU::Matf_X3 unflatten(const ADU::Vecf_X& v) {
		ADU::Matf_X3 res(v.rows() / 3, 3);

		for (int i = 0; i < res.rows(); i++) {
			res(i, 0) = v(i * 3 + 0);
			res(i, 1) = v(i * 3 + 1);
			res(i, 2) = v(i * 3 + 2);
		}

		return res;
	}

	ADU::Real totalEnergy(
		const ADU::Real dt, const ADU::SpMatf& M_sqr, const ADU::SpMatf& W_c_sqr,
		const ADU::Vecf_X& x, const ADU::Vecf_X& x_tilde, 
		const ADU::Vecf_X& p, const ADU::Vecf_X& x_t, const ADU::Vecf_X& lambda_c,
		const Solver::ConstraintsList& csts
	) 
	{
		using namespace ADU;
		Real E{};
	
		E += 0.5_r / (dt * dt) * (M_sqr * (x - x_tilde)).squaredNorm();
		E += 0.5_r * (W_c_sqr * (x - dt * p - x_t + lambda_c)).squaredNorm();
	
		for (int i = 0; i < csts.size(); i++) {
			const std::shared_ptr<Constraint> cs = csts[i];
			E += cs->get_E(x);
		}

		return E;
	}


	ADU::Vecf_X totalGradient(
		const ADU::Matf_X3& x,
		const Solver::ConstraintsList& csts
	) {
		using namespace ADU;
	
		int N = x.rows()*3;
		Vecf_X grad(N);

		for (int i = 0; i < csts.size(); i++) {
			const std::shared_ptr<Constraint> cs = csts[i];
			if (cs->type == 1) {
				cs->get_Grad_U(x, grad);
			}
		}

		return grad;
	}


	ADU::SpMatf totalHess(
		const ADU::Matf_X3& x, const Solver::ConstraintsList& csts
	) {
		using namespace ADU;

		int N = x.rows()*3;
		SpMatf Hess = SpMatf(N, N);
		Vecf_X grad_C(N);

		for (int i = 0; i < csts.size(); i++) {
			grad_C.setZero();
			const std::shared_ptr<Constraint> cs = csts[i];
			if (cs->type == 1) {
				cs->get_Grad_C(x, grad_C);
			}
			//Hess += (grad_C * grad_C.transpose() * cs->k).sparseView();
			Hess += (grad_C * grad_C.transpose()).sparseView();
		}

		return Hess;
	}
}


void ADMMSolverFull_RL_damping::step_GN() {
	using namespace ADU;
	
	time_spans.push_back({});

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
	Vecf_X b_flat(nDynVert * 3);
	b_flat.setZero();
	SpMatf GN_Hess(nDynVert * 3, nDynVert * 3);

	// initial value
	Matf_X3 x_curr(m_nVert, 3);
	Matf_X3 x_prev(m_nVert, 3);
	x_curr.block(0, 0, nDynVert, 3) = x_tilde;
	x_curr.block(nDynVert, 0, m_nVert - nDynVert, 3) = x_0.block(nDynVert, 0, m_nVert - nDynVert, 3);
	x_prev = x_curr;

	if (animator) {
		animator->animate_all(m_vertices, x_curr, v_0, this->m_dt);
	}

	Matf_X3 p(m_nVert, 3); // this should be n*3
	p = v_0;

	if (!warmstart_Uc) { m_Uc.setZero(); }

	if (enable_frictional_contact) {}

	// animate_step
	std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();

	Timer timer("ADMMSolverFull::step()");

	for (int admm_it = 0; admm_it < admm_max_iter; admm_it++) {
		Timer per_iteration_timer("per_iteration");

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
		}

		{
			Timer local_project_timer("elastic_local & contact_local");

			//if (enable_frictional_contact)
			//{ // frictional contact
			//	//Timer local_project_timer("contact_local");

			//	p.block(0, 0, nDynVert, 3) =
			//		(x_curr.block(0, 0, nDynVert, 3) - x_0.block(0, 0, nDynVert, 3) + m_Uc) * m_dt_inv; // p as start velocity 

			//	if (need_recompute_Scc) {
			//		compute_Scc();
			//		need_recompute_Scc = false;
			//	}

			//	// project p into feasible set
			//	project_feasible(p, prox_query->contact_info_list, this->mu, gs_max_iter);
			//}
		}

		{
			Timer local_project_timer("global_propogation");
			for (int ni = 0; ni < 2; ni++) {
				// global
				/*b_flat = - m_M_flat * GaussNewton::flatten(x_curr - x_tilde) -
					m_dt2 * m_W_c_flat * GaussNewton::flatten(x_curr - m_dt * p - x_0 + m_Uc);*/
				b_flat = -m_M_flat * GaussNewton::flatten(x_curr - x_tilde);
				b_flat += -GaussNewton::totalGradient(x_curr, m_constraints);

				// hess
				//GN_Hess = m_M_flat + m_dt2 * m_W_c_flat + m_dt2 * GaussNewton::totalHess(x_curr, m_constraints);
				GN_Hess = m_M_flat + m_dt2 * GaussNewton::totalHess(x_curr, m_constraints);

				m_LLT_solver->compute(GN_Hess);
				if (m_LLT_solver->info() != Eigen::Success) {
					throw std::runtime_error("GNSolver:: Error: LLT failed");
				}
				Vecf_X dx = m_LLT_solver->solve(b_flat);
				x_curr += GaussNewton::unflatten(dx);
				printf("done newton %d\n", ni);
			}
		}
		
		for (auto& ct : m_constraints) {
			if (ct->type == 4) {
				x_curr.row(ct->inds[0]) = std::static_pointer_cast<PinConstraint>(ct)->pin_poistion;
			}
		}

		std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
		std::chrono::duration<double> time_span = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0);
		time_spans.back().push_back(time_span.count());
		x_prev = x_curr;
		printf("done admm %d\n", admm_it);

	}

	step_cnt++;

	//std::cout << x_curr;
	m_velocities.block(0, 0, nDynVert, 3) = (x_curr.block(0, 0, nDynVert, 3) - x_0.block(0, 0, nDynVert, 3)) / m_dt;
	m_velocities.block(nDynVert, 0, m_nVert - nDynVert, 3) = v_0.block(nDynVert, 0, m_nVert - nDynVert, 3);
	m_vertices = x_curr;
}