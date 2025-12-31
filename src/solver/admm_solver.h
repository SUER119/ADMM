//#pragma once
//
//#include "solver/solver.h"
//#include "constraint/constraint.h"
//
//#include <Eigen/SparseCore>
//#include <Eigen/SparseCholesky>
//#include <unsupported/Eigen/SparseExtra>
//
//#include <memory>
//#include <random>
////#include <fstream>
//
//class ADMMSolver :public Solver {
//public:
//	using TripT = Eigen::Triplet<float>;
//	using TripList = std::vector<TripT>;
//	using SpMatT = Eigen::SparseMatrix<float>;
//	using SolverT = Eigen::SimplicialLDLT<SpMatT>;
//
//	ADMMSolver() : Solver() {}
//
//	virtual void init() {
//		if (constraints.size() == 0) {
//			throw std::runtime_error("ADMMSolver::init Error: empty constraints");
//		}
//		int m = constraints.size();
//
//		// construct global matrix
//
//		M = SpMatT(n_Vert, n_Vert);
//		TripList M_trips;
//
//		// M
//		for (int vi = 0; vi < n_Vert; vi++) {
//			M_trips.emplace_back(vi, vi, M_vec(vi));
//		}
//		M.setFromTriplets(M_trips.begin(), M_trips.end());
//
//		// DTWTWD
//		dt2DTWTWD = SpMatT(n_Vert, n_Vert);
//		TripList D_trips;
//		int cdim;
//		for (int ci = 0; ci < m; ci++) {
//			const auto& ct = constraints[ci];
//
//			D_trips.clear();
//			cdim = ct->dim;
//			printf("%d\n", cdim);
//			SpMatT D_m(cdim, n_Vert);
//
//			ct->get_D(D_trips);
//			D_m.setFromTriplets(D_trips.begin(), D_trips.end());
//			
//			float dtw = dt * ct->w;
//			float dt2w2 = dtw * dtw;
//			dt2DTWTWD += dt2w2 * D_m.transpose() * D_m;
//			dt2DTWTW.emplace_back(dt2w2 * D_m.transpose());
//			D.push_back(D_m);
//		}
//
//		A = SpMatT(n_Vert, n_Vert);
//		A += dt2DTWTWD;
//		A += M;
//
//		LLT_solver = std::make_unique<SolverT>();
//		LLT_solver->compute(A);
//		if (LLT_solver->info() != Eigen::Success) {
//			throw std::runtime_error("ADMMSolver::init Error: LLT failed");
//		}
//
//		//// build sparse mat
//		saveMarket(A, "A");
//
//		u = Eigen::MatrixXf(total_m, 3);
//		u.setZero();
//
//		z = Eigen::MatrixXf(total_m, 3);
//		z.setZero();
//		
//		//std::cout << LLT_solver->vectorD().transpose() << std::endl;
//
//		// test (DTWTWD)x == (DTWTW)Dx?
//		std::random_device rd;
//		std::mt19937 e2(rd());
//		std::uniform_real_distribution<> dist(0, 4);
//		Eigen::MatrixXf x_test(n_Vert, 3);
//		for (int i = 0; i < n_Vert; i++) {
//			x_test.row(i) = Eigen::Vector3f{ float(dist(e2)) - 2, float(dist(e2)) - 2,float(dist(e2)) - 2 };
//		}
//		auto Ax1 = dt2DTWTWD * x_test;
//		Eigen::MatrixXf Ax2(n_Vert, 3);
//		Ax2.setZero();
//		for (int c = 0; c < m; c++) {
//			auto Dx_c = D[c] * x_test;
//			Ax2 += dt2DTWTW[c] * Dx_c;
//		}
//
//		printf("diff %f\n", (Ax1 - Ax2).norm());
//
//	}
//
//	virtual void step() {
//
//		for (int i = 0; i < n_Vert; i++) {
//			//velocities.row(i).y() -= 9.8f * dt;
//		}
//
//		PositionT x_tilde = vertices + dt * velocities;
//		PositionT x_curr(x_tilde);
//		PositionT M_x_tilde = M * x_tilde;
//
//		u.setZero();
//
//		int admm_iter = 1;
//		for (int admm_it = 0; admm_it < admm_iter; admm_it++) {
//			std::cout << "iter " << admm_it << std::endl;
//			Eigen::MatrixXf zmu = z - u;
//			PositionT b = Eigen::MatrixXf(n_Vert, 3);
//			b.setZero();
//			int cdim{};
//			for (int ci = 0; ci < constraints.size(); ci++) {
//				const auto& ct = constraints[ci];
//				const auto& Di = D[ci];
//				const auto Dix = Di * x_curr;
//
//				cdim = ct->dim;
//				// u, z == F^T.shape
//				auto& ui = u.block(ct->start_row, 0, cdim, 3);
//				Eigen::MatrixXf zi = ui + Dix;
//				
//				// local
//				ct->prox(zi);
//
//				z.block(ct->start_row, 0, cdim, 3) = zi;
//
//				// lagrangian
//				ui += Dix - zi;
//
//				zmu.block(ct->start_row, 0, cdim, 3) = zi - ui;
//				b += dt2DTWTW[ci] * (zi - ui);
//			}
//
//			auto b_x = dt2DTWTWD * x_tilde;
//			//printf("b-bx norm %f\n", (b - b_x).norm());
//
//			//b += M_x_tilde;
//			b = b_x + M_x_tilde;
//
//			//// global
//			//for (int ci = 0; ci < constraints.size(); ci++) {
//			//	const auto& ct = constraints[ci];
//			//	int r_F{}, c_F{};
//			//	ct->get_F_shape(r_F, c_F);
//			//	b += dt2DTWTW[ci] * zmu.block(c_F * ct->global_m, 0, c_F, r_F);
//			//}
//
//			x_curr = LLT_solver->solve(b);
//		}
//
//		//std::cout << x_curr;
//		velocities = (x_curr - vertices) / dt;
//		vertices = x_curr;
//	}
//
//private:
//	SpMatT A;
//	SpMatT M;
//	SpMatT dt2DTWTWD;
//	std::vector<SpMatT> dt2DTWTW;
//	std::vector<SpMatT> D;
//
//	Eigen::MatrixXf u; // 2m*3
//	Eigen::MatrixXf z; // 2m*3
//
//
//	std::unique_ptr<SolverT> LLT_solver;
//
//
//};