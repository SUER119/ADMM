#include <igl/readOBJ.h>
#include <igl/writeOBJ.h>
#include <igl/writePLY.h>
#include <igl/boundary_facets.h>
#include <igl/adjacency_list.h>
#include <igl/unique.h>
#include <Eigen/Core>
#include <Eigen/Sparse>
#include "polyscope/polyscope.h"
#include "polyscope/surface_mesh.h"
#include "polyscope/curve_network.h"
#include "polyscope/point_cloud.h"

#include "src_config.h"
#include "mesh/mesh_container.h"
#include "solver/admm_solver.h"
#include "solver/admm_full_solver.h"
#include "solver/PBD_solver.h"
#include "solver/XPBD_solver.h"

#include "constraint/constraint.h"
#include "constraint/triangle_constraint.h"
#include "constraint/tetrahedral_constraint.h"
#include "constraint/bending_constraint.h"
#include "constraint/pin_constraint.h"
#include "contact/broad_phase.h"

#include "solver/animator.h"

#include "mediator/mesh_to_constraint.h"
#include "mediator/DCD_validation_check.h"
#include "mediator/toml_to_config.h"

#include "mutils/exception_handle.h"
#include "mutils/cformat.h"
#include "mutils/common_types.h"
#include "mutils/timer.h"
#include "mutils/aux_color.h"

#include "Eigen/Core"

#include "Eigen/Core"

#include <toml++/toml.h>
#include <argparse/argparse.hpp>

#include <string>
#include <filesystem>
#include <memory>
#include <unordered_set>

#include <fstream>
#include <functional>
#include"mutils/cnpy.h"

//#define ADMM_DEBUG
//#define PRINT_AABB

//#define SAME_COMPARE


bool enable_large_scale = false;

using namespace ADU;

void gen_cloth() {
    // generate cloth
    int nrow = 50;
    int ncol = 50;
    ADU::Matf_X3 verts(nrow * ncol, 3);
    ADU::Mati_X3 inds((nrow - 1) * (ncol - 1) * 2, 3);
    ADU::Real grid_len = 0.1_r;
    for (int i = 0; i < nrow; i++) {
        for (int j = 0; j < ncol; j++) {
            verts.row(i * ncol + j) = ADU::Vecf_3(grid_len * i, 0, grid_len * j);
        }
    }
    int fk = 0;
    for (int i = 0; i < nrow - 1; i++) {
        for (int j = 0; j < ncol - 1; j++) {
            int i0 = i * ncol + j;
            int i1 = i * ncol + j + 1;
            int i2 = (i + 1) * ncol + j;
            int i3 = (i + 1) * ncol + j + 1;
            if ((i + j) % 2) {
                inds.row(fk++) = ADU::Veci_3(i0, i1, i3);
                inds.row(fk++) = ADU::Veci_3(i0, i3, i2);
            }
            else {
                inds.row(fk++) = ADU::Veci_3(i0, i1, i2);
                inds.row(fk++) = ADU::Veci_3(i1, i3, i2);
            }
        }
    }

    igl::writeOBJ("./a.obj", verts, inds);
}

class APP {
public:
    std::string name{};
    std::unique_ptr<Solver> solver;
    std::unique_ptr<XPBDSolver> XPBD_solver;

    int end_frame = 2000;

    
    std::shared_ptr<MeshData> mesh;
    Vecf_X mass;
    Real dt = 0.0333_r;
    int sub_step = 1;

    bool enable_XPBD{ false };
    int XPBD_iter{ 100 };

    int pin_start{};
    int pin_end{};
    Matf_XX pin_v; // for visualize

    polyscope::SurfaceMesh* vis_meshP{};
    polyscope::PointCloud* vis_contactP{};
    polyscope::PointCloud* pin_pts{};

    ADU::Matf_X3 tang_vecs;

    unsigned int pause = 1;
    unsigned int export_obj = 0;
    bool use_bin = false;
    bool step = false;
    bool reset = false;

    bool save_res = false;

    bool show_windows = true;

    std::function<void()> end_of_step_callback;

};

APP app;
APPConfig app_config;

std::filesystem::path out_path;

size_t step_idx = 0;

void calc_tangent(const ADU::Matf_X3& verts, int start, int nrow, int ncol, ADU::Matf_X3& tang_vecs, int dir) {
    // check size 
    ADU::Vecf_3 v_up;
    ADU::Vecf_3 v_down;
    ADU::Vecf_3 v_right;
    ADU::Vecf_3 v_left;
    ADU::Vecf_3 v;
    for (int i = 0; i < nrow; i++) {
        for (int j = 0; j < ncol; j++) {
            if (dir == 0) {
                v = verts.row(i * ncol + j + start);

                if (i == 0) v_up.setZero();
                else v_up = verts.row((i - 1) * ncol + j + start).transpose() - v;

                if (i == nrow - 1) v_down.setZero();
                else v_down = verts.row((i + 1) * ncol + j + start).transpose() - v;

                if (j == 0) v_left.setZero();
                else v_left = verts.row(i * ncol + j - 1 + start).transpose() - v;

                if (j == ncol - 1) v_right.setZero();
                else v_right = verts.row(i * ncol + j + 1 + start).transpose() - v;

                tang_vecs.row(i * ncol + j + start) = (v_right + v_down - v_left - v_up).normalized();
            }
            
            if (dir == 1) {
                v = verts.row(i * ncol + j + start);

                if (j == 0) v_left.setZero();
                else v_left = verts.row(i * ncol + j - 1 + start).transpose() - v;

                if (j == ncol - 1) v_right.setZero();
                else v_right = verts.row(i * ncol + j + 1 + start).transpose() - v;

                tang_vecs.row(i * ncol + j + start) = (v_right + - v_left ).normalized();
            }

            if (dir == 2) {
                v = verts.row(i * ncol + j + start);

                if (i == 0) v_up.setZero();
                else v_up = verts.row((i - 1) * ncol + j + start).transpose() - v;

                if (i == nrow - 1) v_down.setZero();
                else v_down = verts.row((i + 1) * ncol + j + start).transpose() - v;

                tang_vecs.row(i * ncol + j + start) = (v_down - v_up).normalized();
            }
        }
    }
}



void main_loop() {
    auto solver = (ADMMSolverFull_RL_damping*)(app.solver.get());
    
    ImGui::CheckboxFlags("pause", (unsigned int*)&app.pause, ImGuiConfigFlags_NavEnableKeyboard); ImGui::SameLine();
    if (ImGui::Button("step")) app.step = true;
    if (ImGui::Button("reset")) app.reset = true;
    ImGui::CheckboxFlags("export obj", (unsigned int*)&app.export_obj, ImGuiConfigFlags_NavEnableKeyboard); ImGui::SameLine();
    

    if (app.reset) {
        // reset solver only
        app.solver->reset(app.mesh->verts, false);
        app.mesh->clear_color();
        app.reset = false;
        app.pause = true;
        step_idx = 0;
    }

    if (!app.pause || app.step) {
        printf("step frame %d\n", step_idx);
        std::cout << ADU::Timer::getLog();
        if (app.name == "rod_twist") { // animate pins
            if (step_idx > 302) {
                app.pause = true;
                return;
            }
            auto& cslist = app.solver->getConstraints();
            // anime pins, rotate from x-axis
            Eigen::Quaternion<ADU::Real> rot_x(Eigen::AngleAxis<ADU::Real>(3.1415926_r * 0.4_r * app.dt, ADU::Vecf_3::UnitX()));
            Eigen::Quaternion<ADU::Real> rot_x_inv(Eigen::AngleAxis<ADU::Real>(-3.1415926_r * 0.4_r * app.dt, ADU::Vecf_3::UnitX()));
            int pi_idx = 0;
            for (int pi = app.pin_start; pi < app.pin_end; pi++) {
                auto& cs = cslist[pi];
                if (cs->type != 4) make_exception("rod twist animate error");
                auto& pin_cs = std::static_pointer_cast<PinConstraint>(cs);
                if (pi_idx % 31 < 15) pin_cs->pin_poistion = rot_x * pin_cs->pin_poistion;
                else  pin_cs->pin_poistion = rot_x_inv * pin_cs->pin_poistion;
                app.pin_v.row(pi_idx) = pin_cs->pin_poistion;
                pi_idx += 1;
            }
            app.pin_pts->updatePointPositions(app.pin_v);
        }

#ifdef SAME_COMPARE
        auto vert_dup = app.solver->m_vertices;
        auto velo_dup = app.solver->m_velocities;
        if (app.enable_XPBD && app.XPBD_solver) {
            app.XPBD_solver->step();
        }
        app.solver->m_vertices = vert_dup;
        app.solver->m_velocities = velo_dup;
        app.solver->step();
#else
        if (app.enable_XPBD && app.XPBD_solver) {
            app.XPBD_solver->step();
        }
        else {
            for (int i = 0; i < app.sub_step; i++ ) app.solver->step();
        }
#endif // SAME_COMPARE

        /*app.tang_vecs.resizeLike(app.solver->getVertices());
        app.tang_vecs.setZero();*/
        auto solver_ptr = static_cast<ADMMSolverFull_RL_damping*>(app.solver.get());
        
        if (app.name == "grid") {
            calc_tangent(app.solver->getVertices(), app.mesh->mesh_list[0]->start_vertIdx, 50, 50, solver_ptr->tangent_vec, 2);
            calc_tangent(app.solver->getVertices(), app.mesh->mesh_list[1]->start_vertIdx, 50, 50, solver_ptr->tangent_vec, 1);
            calc_tangent(app.solver->getVertices(), app.mesh->mesh_list[2]->start_vertIdx, 50, 50, solver_ptr->tangent_vec, 2);
            if (app.show_windows && app.vis_meshP) {
                app.vis_meshP->addVertexVectorQuantity("tangent", solver_ptr->tangent_vec);
            }
        }

        app.step = false; 
        //if (app.export_obj && app.save_res) {
        if (app.export_obj && app.save_res && step_idx % 10 == 0) {
                if (app_config.seperate_out) {
                for (int mesh_id = 0; mesh_id < app.mesh->mesh_list.size(); mesh_id++) {
                    std::string out_file_na = cformat("%s\_%03d\_%05d", app_config.scene_name.c_str(), mesh_id, step_idx);
                    const auto& mesh_obj = app.mesh->mesh_list[mesh_id];
                    const auto& verts = app.solver->getVertices().block(mesh_obj->start_vertIdx, 0, mesh_obj->end_vertIdx - mesh_obj->start_vertIdx, 3);
                    const auto& faces = app.mesh->getFaceInds(mesh_id);
                    if (app.use_bin) {
                        igl::writePLY((out_path / out_file_na).string() + ".ply", verts, faces, igl::FileEncoding::Binary);
                    }
                    else {
                        igl::writeOBJ((out_path / out_file_na).string() + ".obj", verts, faces);
                    }
                    std::cout << "saved to " << out_path / out_file_na << std::endl;
                }
            }
            else {
                std::string out_file_na = cformat("%s\_%05d", app_config.scene_name.c_str(), step_idx);
                if (app.use_bin) {
                    igl::writePLY((out_path / out_file_na).string() + ".ply", app.solver->getVertices(), app.mesh->surface_tris, igl::FileEncoding::Binary);
                }
                else {
                    igl::writeOBJ((out_path / out_file_na).string() + ".obj", app.solver->getVertices(), app.mesh->surface_tris);
                }
                //igl::writePLY((out_path / out_file_na).string() + ".ply", app.solver->getVertices(), app.mesh->surface_tris);
                std::cout << "saved to " << out_path / out_file_na << std::endl;
            }
        }
        step_idx += 1;

        if (app.show_windows && app.vis_meshP) {
            app.vis_meshP->addVertexVectorQuantity("velocity", app.solver->getVelocities());
        }

        if (app.show_windows && app.end_of_step_callback) {
            app.end_of_step_callback();
        }
    }

    if (app.show_windows && app.vis_meshP) {
        app.vis_meshP->updateVertexPositions(app.solver->getVertices());
        app.mesh->clear_color();
    }
    if (app.vis_contactP) {
        auto solver_ptr = static_cast<ADMMSolverFull_RL_damping*>(app.solver.get());
        auto& s_vec = solver_ptr->prox_query->get_SaSb_mean();
        app.vis_contactP->updatePointPositions(app.solver->prox_query->get_contact_points());
        app.vis_contactP->addVectorQuantity("normal", app.solver->prox_query->get_contact_normals());
        app.vis_contactP->addVectorQuantity("S", s_vec);
    }


    if (step_idx > app.end_frame) {
        app.pause = true;
        polyscope::unshow();
        //exit(0);
    }

    
}


int main(int argc, const char* argv[]) {

#ifdef ADMM_DEBUG
    std::filesystem::path resource_path(PROJECT_RESOURCE_PATH);
    //std::string config_path = (resource_path / "scene/test_XPBD_ADMM.toml").string();
    //std::string config_path = (resource_path / "scene/test_XPBD.toml").string();
    //std::string config_path = (resource_path / "scene/moving_obj.toml").string();
    std::string config_path = (resource_path / "scene/rotate_obj.toml").string();
    //std::string config_path = (resource_path / "scene/shell_fall.toml").string();
    //std::string config_path = (resource_path / "scene/2-layers.toml").string();
    //std::string config_path = (resource_path / "scene/10-layers.toml").string();
    //std::string config_path = (resource_path / "scene/10-layers-flat.toml").string();
    //std::string config_path = (resource_path / "scene/10-layers-skew.toml").string();
    //std::string config_path = (resource_path / "scene/torus_fall.toml").string();
    //std::string config_path = (resource_path / "scene/torus_many.toml").string();
    //std::string config_path = (resource_path / "scene/grid.toml").string();
    //std::string config_path = (resource_path / "scene/dress.toml").string();
    //std::string config_path = (resource_path / "scene/dance.toml").string();
    //std::string config_path = (resource_path / "scene/dance_2.toml").string();
    //std::string config_path = (resource_path / "scene/test_GN.toml").string();
    //std::string config_path = (resource_path / "scene/one_million.toml").string();
    //std::string config_path = (resource_path / "scene/dress_shorts_tank.toml").string();
    //std::string config_path = (resource_path / "scene/contact_case.toml").string();
    //std::string config_path = (resource_path / "scene/20-layers.toml").string();
    //std::string config_path = (resource_path / "scene/30-layers.toml").string();
    //std::string config_path = (resource_path / "scene/ribbon.toml").string(); 
    //std::string config_path = (resource_path / "scene/torus_less.toml").string();
    //std::string config_path = (resource_path / "scene/arch.toml").string();
    //std::string config_path = (resource_path / "scene/card.toml").string();
    //std::string config_path = (resource_path / "scene/analytic.toml").string();
    //std::string config_path = (resource_path / "scene/bunny.toml").string();
    //std::string config_path = (resource_path / "scene/damping.toml").string();
    //std::string config_path = (resource_path / "scene/rod_twist.toml").string();
    //std::string config_path = (resource_path / "scene/rod.toml").string();
    //std::string config_path = (resource_path / "scene/ball.toml").string();
    //std::string config_path = (resource_path / "scene/ball_gen.toml").string();
    //std::string config_path = (resource_path / "scene/cylinder.toml").string();
    //std::string config_path = (resource_path / "scene/mat.toml").string();
#else
    argparse::ArgumentParser program("admm_elasticity");
    program.add_argument("config_file_path").help("path of scene config file");
    program.add_argument("resource_file_path").help("path of dir of resource");
    try {
        program.parse_args(argc, argv);
    }
    catch (const std::exception& err) {
        std::cerr << err.what() << std::endl;
        std::cerr << program;
        return 1;
    }

    std::string config_path = program.get<std::string>("config_file_path");
    std::string resource_path_str = program.get<std::string>("resource_file_path");
    std::filesystem::path resource_path(resource_path_str);
#endif


    /*cnpy::NpyArray arr2 = cnpy::npz_load((resource_path / "track/wander_AB.npz").string(), "pos");
    for (int i = 0; i < arr2.shape.size(); i++) {
        std::cout << arr2.shape[i] << " ";
    }
    for (int i = 0; i < arr2.shape[0]; i++) {
        for (int j = 0; j < 3; j++) {
            std::cout << arr2.data<double>()[i * 3 + j] << " ";
        }
        std::cout << "\n";
    }
    exit(-1);*/

    /*gen_cloth();
    exit(0);*/

    Eigen::setNbThreads(12);
    int n = Eigen::nbThreads();
    Eigen::initParallel();

    app_config.load_config(config_path);

    app.name = app_config.scene_name;

    out_path = std::filesystem::path(app_config.out_file);
    if (!std::filesystem::exists(out_path)) {
        try {
            std::filesystem::create_directories(out_path);
            app.save_res = true;
        }
        catch (const std::exception& e) {
            app.save_res = false;
        }
    }
    else {
        app.save_res = true;
    }

    app.use_bin = app_config.out_bin;
    app.show_windows = app_config.show_windows;
    app.end_frame = app_config.end_frame;
    //app.dt = app_config.global.dt;
    app.sub_step = app_config.global.sub_step;
    app.dt = app_config.global.dt / app.sub_step;

    // simulated mesh
    app.mesh = std::make_shared<MeshData>();

    app.enable_XPBD = app_config.xpbd.use_XPBD;
    app.XPBD_iter = app_config.xpbd.XPBD_iter;

    std::vector<size_t> mesh_id_list;
    std::vector<PhyxMaterial> material_list;
    int static_mesh_id_begin;
    int static_vert_begin;
    printf("loading mesh...\n");
    for (int i = 0; i < app_config.meshes.size(); i++) {
        auto& mesh = app_config.meshes[i];
        if (mesh.f.type == "tri") {
            size_t mesh_id = app.mesh->add_mesh((resource_path / mesh.f.path).string(), MeshData::TRI, mesh.density, mesh.f.color_id);
            if (app_config.mesh_post.center_mesh_ids.count(mesh_id)) app.mesh->centerlize(mesh_id);
            if (app.name == "dance_3" && mesh_id == 2) {
                app.mesh->scale(9.75, 9.8, 9.9, mesh_id);
            }
            else if (app.name == "dance_3" && mesh_id == 3) {
                app.mesh->scale(11.2, 11.2, 11.4, mesh_id);
            } 
            else {
                app.mesh->scale(mesh.t.scale, mesh_id);
            }
            Eigen::Quaternion<ADU::Real> q_x(Eigen::AngleAxis<ADU::Real>(3.1415926_r * mesh.t.rotate.x() / 180.0_r, ADU::Vecf_3::UnitX()));
            Eigen::Quaternion<ADU::Real> q_y(Eigen::AngleAxis<ADU::Real>(3.1415926_r * mesh.t.rotate.y() / 180.0_r, ADU::Vecf_3::UnitY()));
            Eigen::Quaternion<ADU::Real> q_z(Eigen::AngleAxis<ADU::Real>(3.1415926_r * mesh.t.rotate.z() / 180.0_r, ADU::Vecf_3::UnitZ()));
            app.mesh->roatate(q_z * q_y * q_x, mesh_id);
            app.mesh->translate(mesh.t.translate, mesh_id);
            auto material = PhyxMaterial(mesh.density, mesh.k.stretch, mesh.k.min_limit, mesh.k.max_limit, mesh.k.bending, mesh.k.use_limit);
            mesh_id_list.push_back(mesh_id);
            material_list.push_back(material);
        }
        else if (mesh.f.type == "tet") {
            size_t mesh_id = app.mesh->add_mesh((resource_path / mesh.f.path).string(), MeshData::TET, mesh.density, mesh.f.color_id);
            if (app_config.mesh_post.center_mesh_ids.count(mesh_id)) app.mesh->centerlize(mesh_id);
            Eigen::Quaternion<ADU::Real> q_x(Eigen::AngleAxis<ADU::Real>(3.1415926_r * mesh.t.rotate.x() / 180.0_r, ADU::Vecf_3::UnitX()));
            Eigen::Quaternion<ADU::Real> q_y(Eigen::AngleAxis<ADU::Real>(3.1415926_r * mesh.t.rotate.y() / 180.0_r, ADU::Vecf_3::UnitY()));
            Eigen::Quaternion<ADU::Real> q_z(Eigen::AngleAxis<ADU::Real>(3.1415926_r * mesh.t.rotate.z() / 180.0_r, ADU::Vecf_3::UnitZ()));
            app.mesh->roatate(q_z * q_y * q_x, mesh_id);
            app.mesh->scale(mesh.t.scale, mesh_id);
            app.mesh->translate(mesh.t.translate, mesh_id);
            auto material = PhyxMaterial(mesh.density, mesh.k.stretch, mesh.k.min_limit, mesh.k.max_limit, mesh.k.use_limit);
            mesh_id_list.push_back(mesh_id);
            material_list.push_back(material);
        }
    }
    printf("done loading mesh\n");

    static_mesh_id_begin = mesh_id_list.size();
    static_vert_begin = app.mesh->verts.rows();
    std::vector<std::pair<size_t, std::string>> mesh_animate_info;
    for (int i = 0; i < app_config.meshes.size(); i++) {
        auto& mesh = app_config.meshes[i];
        if (mesh.f.type == "static") {
            size_t mesh_id = app.mesh->add_mesh((resource_path / mesh.f.path).string(), MeshData::STATIC, 1e12_r, mesh.f.color_id);
            if (app_config.mesh_post.center_mesh_ids.count(mesh_id)) app.mesh->centerlize(mesh_id);
            app.mesh->scale(mesh.t.scale, mesh_id);
            Eigen::Quaternion<ADU::Real> q_x(Eigen::AngleAxis<ADU::Real>(3.1415926_r * mesh.t.rotate.x() / 180.0_r, ADU::Vecf_3::UnitX()));
            Eigen::Quaternion<ADU::Real> q_y(Eigen::AngleAxis<ADU::Real>(3.1415926_r * mesh.t.rotate.y() / 180.0_r, ADU::Vecf_3::UnitY()));
            Eigen::Quaternion<ADU::Real> q_z(Eigen::AngleAxis<ADU::Real>(3.1415926_r * mesh.t.rotate.z() / 180.0_r, ADU::Vecf_3::UnitZ()));
            app.mesh->roatate(q_z * q_y * q_x, mesh_id);
            app.mesh->translate(mesh.t.translate, mesh_id);
            auto material = PhyxMaterial(mesh.density, mesh.k.stretch, mesh.k.min_limit, mesh.k.max_limit, mesh.k.bending, mesh.k.use_limit);
            mesh_id_list.push_back(mesh_id);
            material_list.push_back(material);
            app.mesh->mesh_list[mesh_id]->is_static = true;
            if (mesh.animate_path != "") mesh_animate_info.push_back({ mesh_id, mesh.animate_path });
        }
    }


#ifdef PRINT_AABB
    std::cout << "mesh list size: " << app.mesh->mesh_list.size() << "\n";
    app.mesh->compuite_AABB();
    app.mesh->print_AABB();
#endif // PRINT_AABB

    app.mesh->precompute_geometry_info();
    app.mesh->static_mesh_id_begin = static_mesh_id_begin;
    app.mesh->static_vert_begin = static_vert_begin;
    
    

    std::unordered_set<int> surf_vinds_set;
    for (int i = 0; i < app.mesh->surface_vinds.rows(); i++) {
        surf_vinds_set.insert(app.mesh->surface_vinds(i));
    }

    ADU::Veci_X is_static(app.mesh->verts.rows());
    for (auto& m : app.mesh->mesh_list) {
        for (int i = m->start_vertIdx; i < m->end_vertIdx; i++) {
            is_static(i) = int(m->is_static);
        }
    }
    app.mesh->is_static = is_static;

    int mi = 0;
    for (auto& m : app.mesh->mesh_list) {
        printf("mesh %d: %d-%d\n", mi++, m->start_vertIdx, m->end_vertIdx - 1);
        auto ccc = CoolColor::color(m->color_id);
        printf("(%f, %f, %f)\n", ccc.x(), ccc.y(), ccc.z());
    }

    printf("tet number: %d\n", app.mesh->tets.rows());

    for (int i = 0; i < app.mesh->boundary_vinds_edges.rows(); i++) {
        if (i % 2 == 0) std::cout << app.mesh->boundary_vinds_edges.row(i) << ", ";
    }
    std::cout << "\n";

    //app.mesh->get_mass(app_config.global.density, app.mass);
    app.mesh->get_mass(app.mass);

    //app.solver = std::make_unique<ADMMSolverFull_Jacobi>();
    app.solver = std::make_unique<ADMMSolverFull_RL_damping>();
    //app.solver = std::make_unique<ADMMSolverFull_ICA>();
    //app.solver = std::make_unique<ADMMSolverFull_Contact>();
    //app.solver = std::make_unique<ADMMSolverFull>();
    //ADMMSolverFull* solver = static_cast<ADMMSolverFull*>(app.solver.get());
    //ADMMSolverFull* solver = static_cast<ADMMSolverFull_ZXU*>(app.solver.get());

    //ADMMSolverFull_ICA* solver = static_cast<ADMMSolverFull_ICA*>(app.solver.get());
    //ADMMSolverFull_Contact* solver = static_cast<ADMMSolverFull_Contact*>(app.solver.get());
    ADMMSolverFull_RL_damping* solver = static_cast<ADMMSolverFull_RL_damping*>(app.solver.get());
    //ADMMSolverFull_Jacobi* solver = static_cast<ADMMSolverFull_Jacobi*>(app.solver.get());

    solver->static_mesh_id_begin = static_mesh_id_begin;
    solver->static_vert_begin = static_vert_begin;

    solver->vinds_surf_set = surf_vinds_set;
    solver->enable_frictional_contact = app_config.solver.contact.enable;
    solver->warmstart_Ue = app_config.solver.admm.warmstart_Ue;
    solver->warmstart_Uc = app_config.solver.admm.warmstart_Uc;
    solver->admm_max_iter = app_config.solver.admm.admm_max_iter;
    solver->collision_detection_interval = app_config.solver.admm.DCD_interval;
    solver->gs_max_iter = app_config.solver.admm.GS_max_iter;
    //solver->contact_w = app_config.solver.contact.contact_w;
    ADU::Real w_scale = app_config.solver.contact.w_scale;
    solver->kappa = app_config.solver.contact.kappa;
    solver->beta = app_config.solver.contact.beta;
    solver->mu = app_config.solver.contact.mu;
    solver->g = app_config.global.g;

    solver->use_CCD = app_config.solver.contact.use_CCD;

    solver->coloring_parallel_contact = false;

    solver->damp_k_L = app_config.solver.damp.kl;
    solver->damp_k_M = app_config.solver.damp.km;

    solver->m_vStatic = is_static;

    solver->use_unique_contact = app_config.solver.contact.unique;

    // W_c
    solver->contact_w_list.resize(app.mesh->verts.rows());
    solver->contact_w_inv_list.resize(app.mesh->verts.rows());
    solver->contact_w_list.setConstant(1e12_r);
    solver->contact_w_inv_list.setZero();
    if (app_config.solver.contact.use_heu_wc) {
        solver->use_heuristic_W_c = true;
        solver->heu_sigma = app_config.solver.contact.wc_sigma;
        solver->heu_beta = app_config.solver.contact.wc_beta;
    }
    else {
        //for (int vi = 0; vi < app.mesh->verts.rows(); vi++) {
        for (int vi = 0; vi < app.mesh->static_vert_begin; vi++) {
            solver->contact_w_list(vi) = app.mass(vi) / (app.dt * app.dt) * w_scale;
            //printf("%f ", solver->contact_w_list(vi));
            solver->contact_w_inv_list(vi) = 1.0_r / solver->contact_w_list(vi);
        }
    }


    if (app.name == "one million") enable_large_scale = true;
    if (enable_large_scale) {
        printf("enable large scale\n");
        solver->enable_large_scale = true;
        for (int i = 0; i < app.mesh->mesh_list.size(); i++) {
            auto& m = app.mesh->mesh_list[i];
            if (m->type != MeshData::STATIC) { // implies that dynamic mesh are ahead of static mesh
                solver->se_idx_list.push_back({ m->start_vertIdx, m->end_vertIdx });
            }
        }
        solver->mesh_num = solver->se_idx_list.size();
    }

    // constraints
    Solver::ConstraintsList cslist;
    Solver::XPBDConstraintList XPBD_cslist;
    for (int i = 0; i < mesh_id_list.size(); i++) {
        Mesh2Constraint::geometry_to_constraints(*app.mesh, mesh_id_list[i], material_list[i], cslist, XPBD_cslist);
    }

    // sum to nVerts
    // pin 
    if (app_config.scene_name == "rod_twist") {
        std::vector<int> pin_inds;
        for (int i = 0; i < 4; i++) {
            for (auto& pi : app_config.global.pin_ids) {
                pin_inds.push_back(app.mesh->get_mesh(i).start_vertIdx + pi);
            }
        }
        app_config.global.pin_ids = pin_inds;
    }
    app.solver->addPins(app_config.global.pin_ids);

    app.pin_v.resize(app_config.global.pin_ids.size(), 3); // for visualize
    Mesh2Constraint::pin_to_constraints(*app.mesh, app_config.global.pin_ids, cslist, app.pin_v, is_static, app.pin_start, app.pin_end);

    app.solver->add_constraints(cslist);
    app.solver->add_XPBDConstraints(XPBD_cslist);

    // nodal collision 
    /*Solver::NodalCollisionConstraintsList nodal_cslist;
    Mesh2Constraint::nodal_to_constraints(*app.mesh, app_config.global.pin_ids, cslist, nodal_cslist);
    app.solver->add_nodal_constraints(nodal_cslist);*/

    app.solver->m_nCDim = Mesh2Constraint::curr_start_row;

    // proximal query 
    ContactParameter::set_broadphase_radius(app_config.dcd.broad.radius);
    ContactParameter::set_thickness(app_config.dcd.narrow.thickness);

    app.solver->prox_query = std::make_unique<ProximalQuery>(app.mesh, app_config.dcd.narrow.max_collision);
    BroadPhase_embree::BVH_TYPE bvh_type;

    if (app_config.dcd.broad.strategy == "rebuild") bvh_type = BroadPhase_embree::BVH_TYPE::REBUILD;
    if (app_config.dcd.broad.strategy == "refit") bvh_type = BroadPhase_embree::BVH_TYPE::REFIT;
    else bvh_type = BroadPhase_embree::BVH_TYPE::REBUILD;

    app.solver->prox_query->broad_phase = std::make_shared<BroadPhase_embree>(bvh_type);
    app.solver->prox_query->broad_phase->mesh = app.mesh;
    app.solver->prox_query->broad_phase->build();

    /*app.solver->prox_query->broad_phase = std::make_shared<BroadPhase_simpleBVH>();
    app.solver->prox_query->broad_phase->mesh = app.mesh;
    app.solver->prox_query->broad_phase->build();*/

    if (!thickness_validation_check(*(app.mesh))) {
        ADU::make_exception("thickness_validation_check failed", false);
    }

    // obstacle
    for (int i = 0; i < app_config.colliders.size(); i++) {
        app.solver->addObstacle(
            std::make_shared<PlaneObstacle>(
                app_config.colliders[i].center,
                app_config.colliders[i].halfside,
                app_config.colliders[i].normal));
    }

    app.solver->animator = std::make_unique<ScriptAnimator>();
    app.solver->animator->mesh = app.mesh;
    for (const auto& p : mesh_animate_info) {
        app.solver->animator->attach_animate2mesh(p.first, (resource_path / p.second).string());
    }

    if (app.name.find("grid") != std::string::npos) {
        solver->use_anisotropy = true;
    }

    app.solver->init(app.mesh->verts, app.mass, app.dt);

    if (app.enable_XPBD) {
        printf("enable XPBD, initializing...\n");
        app.XPBD_solver = std::make_unique<XPBDSolver>();
        printf("xpbd iter: %d\n", app.XPBD_iter);
        app.XPBD_solver->init(app.solver.get(), app.XPBD_iter, app.sub_step);
        app.XPBD_solver->contact_stiffness = app_config.solver.contact.w_scale;
    }



    //std::vector<Vecf_3> mcenter_list;
    //std::vector<Vecf_3> mvel_list;
    //if (app.name.find("analytic") != std::string::npos) {
    //    app.end_of_step_callback = [&]()
    //        {
    //            // get center position
    //            auto mcenter = app.mesh->getMassCenter(0, app.mass, app.solver->getVertices());
    //            mcenter_list.push_back(mcenter);
    //            // get center velocity
    //            auto mvel = app.mesh->getMassWeightedVelocity(0, app.mass, app.solver->getVelocities());
    //            mvel_list.push_back(mvel);
    //        };
    //}
    //std::vector<int> contact_num_list;
    //if (app.name.find("rod_twist") != std::string::npos || app.name.find("10-layers-skew") != std::string::npos || app.name.find("20-layers") != std::string::npos ||
    //    app.name.find("dance_Y") != std::string::npos || app.name.find("torus") != std::string::npos) {
    //    app.end_of_step_callback = [&]()
    //        {
    //            int contact_number = solver->prox_query->contact_info_list.size();
    //            contact_num_list.push_back(contact_number);
    //        };
    //}

    //if (app.name.find("rod_twist") != std::string::npos || app.name.find("10-layers-skew") != std::string::npos) {
    //    solver->out_residual = true;
    //}

    polyscope::init();
    if (app.show_windows) {
        // viewer
        polyscope::registerSurfaceMesh("surface", app.mesh->verts, app.mesh->surface_tris);
        polyscope::registerPointCloud("contact", app.solver->prox_query->get_contact_points());

        if (!app_config.global.pin_ids.empty()) {
            polyscope::registerPointCloud("pin", app.pin_v); // ground
            app.pin_pts = polyscope::getPointCloud("pin");
        }

        polyscope::view::resetCameraToHomeView();
        polyscope::options::automaticallyComputeSceneExtents = false;
        polyscope::state::lengthScale = app_config.viewer.scale;

        app.vis_meshP = polyscope::getSurfaceMesh("surface");
        app.vis_contactP = polyscope::getPointCloud("contact");

        app.vis_meshP->addFaceColorQuantity("mesh color", app.mesh->f_colors);

        polyscope::options::groundPlaneEnabled = app_config.viewer.enable_ground;
        polyscope::view::bgColor = { 
            (float)app_config.viewer.background_color.x(), 
            (float)app_config.viewer.background_color.x(), 
            (float)app_config.viewer.background_color.x(), 
            (float)0.0_r};
    }
    polyscope::state::userCallback = main_loop;
    polyscope::show();
   
    std::cout << "max collision num: " << solver->prox_query->hist_max_collision_num << "\n";
    std::cout << "logger:\n";
    std::cout << ADU::Timer::getLog();
     
    //if (app.name.find("analytic") != std::string::npos) {
    //    std::cout << "saving analytic result\n";
    //    std::ofstream outfile;
    //    outfile.open(app.name + ".csv");
    //    outfile << "px, py, pz, vx, vy, vz\n";
    //    for (int i = 0; i < mcenter_list.size(); i++) {
    //        const auto& c = mcenter_list[i];
    //        const auto& v = mvel_list[i];
    //        outfile << c.x() << "," << c.y() << "," << c.z() << ",";
    //        outfile << v.x() << "," << v.y() << "," << v.z() << "\n" ;
    //    }
    //    outfile.close();
    //    std::cout << "analytic result saved, total " << mcenter_list.size() << " steps \n";
    //}

    //if (/*app.name.find("rod_twist") != std::string::npos ||*/ app.name.find("10-layers-skew") != std::string::npos) {
    //    std::cout << "saving residual result\n";

    //    const auto& pr_list = solver->primal_residual;
    //    const auto& dr_list = solver->dual_residual;
    //    const auto& cr_list = solver->combined_residual;

    //    for (int i = 0; i < pr_list.size(); i++) {
    //        std::ofstream outfile;
    //        outfile.open(app.name + "_" + std::to_string(i) + "_residual.csv");
    //        outfile << "pr, dr, cr\n";
    //        const auto& pl = pr_list[i];
    //        const auto& dl = dr_list[i];
    //        const auto& cl = cr_list[i];


    //        for (int i = 0; i < pl.size(); i++) {
    //            outfile << pl[i] << "," << dl[i] << "," << cl[i] << "\n";
    //        }
    //        outfile.close();
    //    }
    //    std::cout << "analytic result saved, total " << mcenter_list.size() << " steps \n";
    //}
    //if (app.name.find("rod_twist") != std::string::npos || app.name.find("10-layers-skew") != std::string::npos || app.name.find("20-layers") != std::string::npos ||
    //    app.name.find("dance_Y") != std::string::npos || app.name.find("torus") != std::string::npos) {
    //    std::ofstream outfile;
    //    outfile.open(app.name + "_" + "_contact_number.csv");
    //    outfile << "contact_num\n";
    //    for (int i = 0; i < contact_num_list.size(); i++) {
    //        outfile << contact_num_list[i] << "\n";
    //    }

    //    std::cout << "contact number result saved\n";

    //    outfile.close();
    //}
    
    if (app.name.find("rod_twist") != std::string::npos || app.name.find("10-layers-skew") != std::string::npos ||
        app.name.find("dance_Y_whole2") != std::string::npos) { //  app.name.find("10-layers-skew") != std::string::npos
        std::cout << "saving residual result\n";

        std::vector<std::vector<Real>> xr_list;
        std::vector<std::vector<Real>> t_list;
        if (app.XPBD_solver) {
            xr_list = app.XPBD_solver->x_residual;
            t_list = app.XPBD_solver->time_spans;
        }
        else {
            t_list = solver->time_spans;
            xr_list = solver->x_residual;
        }

        for (int i = 0; i < xr_list.size(); i++) {
            std::ofstream outfile;
            outfile.open(app.name + "_" + std::to_string(i) + "_x_residual.csv");
            outfile << "time, xr\n";
            const auto& xl = xr_list[i];
            const auto& tl = t_list[i];

            for (int i = 0; i < xl.size(); i++) {
                outfile << tl[i] << ", " << xl[i] << "\n";
            }
            outfile.close();
        }
        //std::cout << "analytic result saved, total " << mcenter_list.size() << " steps \n";
    }

#ifdef PROFILE_RR
    if (app.XPBD_solver) {
        std::ofstream outfile;
        outfile.open(app.name + "_xpbd.csv");
        if (outfile.is_open()) {
            std::cout << "saving xpbd analytic result\n";
            for (auto& rr : app.XPBD_solver->rr_list) {
                for (ADU::Real r : rr) {
                    outfile << r << ",";
                }
                outfile << "\n";
            }
            outfile.close();
            printf("saved\n");
        }
        else {
            printf("open file saving rr failed!\n");
        }
    }
    else {
        std::ofstream outfile;
        outfile.open(app.name + "_admm.csv");
        if (outfile.is_open()) {
            std::cout << "saving admm analytic result\n";
            for (auto& rr : solver->rr_list) {
                for (ADU::Real r : rr) {
                    outfile << r << ",";
                }
                outfile << "\n";
            }
            outfile.close();
            printf("saved\n");
        }
        else {
            printf("open file saving rr failed!\n");
        }
    }
#endif // PROFILE_RR

}



// write data
/*std::ofstream fdr_c_list("dr_c_list");
    std::ofstream fdri_c_list("dri_c_list");
    std::ofstream fdr_e_list("dr_e_list");
    std::ofstream fdri_e_list("dri_e_list");
    std::ofstream fpr_c_list("pr_c_list");
    std::ofstream fpri_c_list("pri_c_list");
    std::ofstream fpr_e_list("pr_e_list");
    std::ofstream fpri_e_list("pri_e_list");

    for (int step_i = 0; step_i < solver->step_cnt; step_i++) {
        auto& dr_c_list = solver->dr_c_list[step_i];
        for (auto& drc : dr_c_list) {
            fdr_c_list << drc << " ";
        }
        fdr_c_list << "\n";

        auto& dri_c_list = solver->dri_c_list[step_i];
        for (auto& drc : dr_c_list) {
            fdri_c_list << drc << " ";
        }
        fdri_c_list << "\n";

        auto& dr_e_list = solver->dr_e_list[step_i];
        for (auto& dre : dr_e_list) {
            fdr_e_list << dre << " ";
        }
        fdr_e_list << "\n";

        auto& dri_e_list = solver->dri_e_list[step_i];
        for (auto& drie : dri_e_list) {
            fdri_e_list << drie << " ";
        }
        fdri_e_list << "\n";

        auto& pr_c_list = solver->pr_c_list[step_i];
        for (auto& prc : pr_c_list) {
            fpr_c_list << prc << " ";
        }
        fpr_c_list << "\n";

        auto& pri_c_list = solver->pri_c_list[step_i];
        for (auto& pric : pri_c_list) {
            fpri_c_list << pric << " ";
        }
        fpri_c_list << "\n";

        auto& pr_e_list = solver->pr_e_list[step_i];
        for (auto& pre : pr_e_list) {
            fpr_e_list << pre << " ";
        }
        fpr_e_list << "\n";

        auto& pri_e_list = solver->pri_e_list[step_i];
        for (auto& prie : pri_e_list) {
            fpri_e_list << prie << " ";
        }
        fpri_e_list << "\n";
    }

    fdr_c_list.close();
    fdri_c_list.close();
    fdr_e_list.close();
    fdri_e_list.close();
    fpr_c_list.close();
    fpri_c_list.close();
    fpr_e_list.close();
    fpri_e_list.close();*/