// ================================================================================
// pyvale: the python validation engine
// License: MIT
// Copyright (C) 2025 The Computer Aided Validation Team
// ================================================================================

#ifndef RTRAYINTERSECT_H
#define RTRAYINTERSECT_H

// STD header files
#include <array>
#include <vector>

// ray tracer header files
#include "rteigentypes.h"
#include "rtray.h"
#include "rthitrecord.h"
#include "rtbvh.h"
#include "rtelemconstants.h"
#include "rtcolorsampling.h"
#include "rtshapefuncs.h"

// ================================================================================
// Intersection output structure
// ================================================================================

/**
 * @brief Aggregated output of ray–element intersection tests within a BVH node.
 *
 * Stores interpolation coordinates on the element (e.g. barycentric, bilinear,
 * or parametric coordinates), geometric normals, and ray parameters t for all
 * elements in a BVH node.
 */
// Struct size: 
// elem_interp_coords: MAX_ELEMENTS_PER_LEAF (currently = 4) x 3 (u,v,w per element) x 8 (double) = 96 bytes
// geometric_normals: MAX_ELEMENTS_PER_LEAF (currently = 4) x 3 (x,y,z per element) x 8 (double) = 96 bytes
// t_values: MAX_ELEMENTS_PER_LEAF (currently = 4) x 8 (double) = 32 bytes 
// Total: 224 bytes
struct IntersectionOutput {
    Eigen::ArrayXXd elem_interp_coords; // E.g., barycentric coordinates for TRI3, bilinear interpolation coords for QUAD4
    EiVectorD3d geometric_normals;
    Eigen::Array<double, Eigen::Dynamic, 1> t_values;
};

// ================================================================================
// Element coordinates and hit interpolation
// ================================================================================

/**
 * @brief Loads one element's world-space node coordinates from a BLAS leaf.
 *
 * @tparam Nodes Number of nodes per element.
 * @param[in] coordinates Packed coordinates in [element, node, xyz] order.
 * @param[in] element_idx Zero-based element index within the leaf, not the mesh.
 * @return A fixed-size array of XYZ row vectors in element connectivity order.
 */
template<ElementNodeCount Nodes>
std::array<EiVector3d, Nodes> load_element_nodes(
    const std::vector<double>& coordinates, Eigen::Index element_idx)
{
    std::array<EiVector3d, Nodes> nodes;
    const double* xyz = coordinates.data() + element_idx * Nodes * NODE_COORDINATES;
    for (auto& node : nodes) {
        node = Eigen::Map<const EiVector3d>(xyz);
        xyz += NODE_COORDINATES;
    }
    return nodes;
}

/**
 * @brief Updates the face colour and shading normal at the closest hit in a BLAS leaf.
 *
 * TRI3 hits already contain barycentric weights in node order. Other elements
 * evaluate their shape functions at the first two stored parent coordinates.
 * The same weights interpolate nodal UVs and, when requested, nodal normals.
 * Solid colours are stored once per face and need no interpolation.
 *
 * @tparam Nodes Number of nodes per element.
 * @tparam Mode FLAT uses the geometric normal; ANGLE_AVG_BLENDED interpolates
 *              nodal normals. BLENDED uses nodal normals for TRI3 and the
 *              surface Jacobian for all other elements.
 * @tparam Surface Selects per-face RGB values or per-node UV pairs in leaf.face_color.
 * @param[in,out] hit Supplies the interpolation coordinates and geometric normal.
 *                    Receives the face colour and unnormalised shading normal.
 * @param[in] leaf BLAS leaf containing the intersected element's packed nodal data.
 * @param[in] texture Texture to sample for textured surfaces; unused for solid colours.
 * @param[in] element_idx Zero-based element index within the leaf.
 */
template<ElementNodeCount Nodes, ShadingType Mode, SurfaceType Surface>
void overwrite_intersection(HitRecord& hit, const BLAS_Node& leaf,
    const Texture& texture, Eigen::Index element_idx)
{
    constexpr bool use_nodal_normals = Mode == ShadingType::ANGLE_AVG_BLENDED ||
        (Mode == ShadingType::BLENDED && Nodes == TRI3);
    const auto& coords = hit.elem_interp_coords;

    if constexpr (Surface == SurfaceType::SOLID_COLOR) {
        hit.face_color = Eigen::Map<const EiVector3d>(
            leaf.face_color.data() + element_idx * EiVector3d::SizeAtCompileTime);
    }

    if constexpr (Surface == SurfaceType::TEXTURE || use_nodal_normals) {
        const auto weights = [&] {
            if constexpr (Nodes == TRI3) {
                return coords;
            } else {
                return shapefuncs::compute_shape<Nodes>(coords.x(), coords.y());
            }
        }();
        const Eigen::Index first_node = element_idx * Nodes;

        if constexpr (use_nodal_normals) {
            using Normals = Eigen::Matrix<double, Nodes, NODE_COORDINATES, Eigen::RowMajor>;
            const Eigen::Map<const Normals> normals(
                leaf.node_normals.data() + first_node * NODE_COORDINATES);
            hit.normal_shading = weights * normals;
        }
        if constexpr (Surface == SurfaceType::TEXTURE) {
            using UVs = Eigen::Matrix<double, Nodes, UV_COORDINATES, Eigen::RowMajor>;
            const Eigen::Map<const UVs> uvs(
                leaf.face_color.data() + first_node * UV_COORDINATES);
            hit.face_color = texsampler::sample_texture(texture, (weights * uvs).array());
        }
    }

    if constexpr (Mode == ShadingType::FLAT) {
        hit.normal_shading = hit.normal_surface;
    } else if constexpr (!use_nodal_normals) {
        const auto nodes = load_element_nodes<Nodes>(leaf.node_coords, element_idx);
        const auto jacobian = shapefuncs::get_face_jacobian(coords.x(), coords.y(), nodes);
        hit.normal_shading = jacobian.col(0).cross(jacobian.col(1)).transpose();
    }
}

// ================================================================================
// Ray-mesh element intersections
// ================================================================================
// For curved elements, these are leaf entry points - i.e., not directly ray-element
// intersection calculators - these are stored in the next section

/**
 * @brief Intersects a ray with TRI3 elements stored in a BVH node.
 *
 * Vectorised implementation of the Möller–Trumbore algorithm for all TRI3
 * elements in a node. Returns interpolation coordinates (barycentrics),
 * geometric normals, and t values for each element.
 *
 * @param[in] ray (const Ray&) Ray to intersect with the triangles
 * @param[in] node_coords (const std::vector<double>&) Packed nodal coordinates
 *            for all TRI3 elements in this node
 * @param[in] bvh_node_triangle_count (unsigned int) Number of TRI3 elements in this node
 *
 * @return (IntersectionOutput) Intersection data for all triangles in the node.
 */
IntersectionOutput intersect_bvh_tri3(const Ray& ray,
    const std::vector<double>& node_coords,
    const unsigned int bvh_node_triangle_count);

/**
 * @brief Intersects a ray with QUAD4 elements stored in a BVH node.
 *
 * Uses the bilinear patch intersection algorithm for general (possibly
 * non-planar) quads to compute geometric normals and t values. Hit
 * coordinates are returned in the parent domain [-1, 1] on each axis.
 *
 * @param[in] ray (const Ray&) Ray to intersect with the quads
 * @param[in] node_coords (const std::vector<double>&) Packed nodal coordinates
 *            for all QUAD4 elements in this node
 * @param[in] bvh_node_quad_count (unsigned int) Number of QUAD4 elements in this node
 *
 * @return (IntersectionOutput) Intersection data for all quads in the node.
 */
IntersectionOutput intersect_bvh_quad4(const Ray& ray,
    const std::vector<double>& node_coords,
    const unsigned int bvh_node_quad_count);

/**
 * @brief Intersects a ray with QUAD8 elements stored in a BVH node.
 *
 * For curved QUAD8 elements, this function is a leaf entry point:
 *  - Evaluates per-element intersection (via Newton-based solver),
 *  - Returns per-element parametric coordinates and geometric normals.
 *
 * @param[in] ray (const Ray&) Ray to intersect with the elements
 * @param[in] node_coords (const std::vector<double>&) Packed nodal coordinates
 *            for all QUAD8 elements in this node
 * @param[in] bvh_node_quad_count (unsigned int) Number of QUAD8 elements in this node
 *
 * @return (IntersectionOutput) Intersection data for all QUAD8 elements in the node.
 */
IntersectionOutput intersect_bvh_quad8(const Ray& ray,
    const std::vector<double>& node_coords,
    const unsigned int bvh_node_quad_count);
    
/**
 * @brief Intersects a ray with QUAD9 elements stored in a BVH node.
 *
 * For curved QUAD9 elements, this function:
 *  - Runs sub-triangle Möller–Trumbore seeding,
 *  - Refines the solution with a damped Newton solver on the quadratic patch,
 *  - Returns parametric (xi, eta), geometric normals and t values.
 *
 * @param[in] ray (const Ray&) Ray to intersect with the elements
 * @param[in] node_coords (const std::vector<double>&) Packed nodal coordinates
 *            for all QUAD9 elements in this node
 * @param[in] bvh_node_quad_count (unsigned int) Number of QUAD9 elements in this node
 *
 * @return (IntersectionOutput) Intersection data for all QUAD9 elements in the node.
 */
IntersectionOutput intersect_bvh_quad9(const Ray& ray,
    const std::vector<double>& node_coords,
    const unsigned int bvh_node_quad_count);

/**
 * @brief Intersects a ray with TRI6 elements stored in a BVH node.
 *
 * Uses a combination of sub-triangle linear intersections and a Newton
 * solver on the quadratic surface to obtain intersection t and parametric
 * coordinates for TRI6 elements.
 *
 * @param[in] ray (const Ray&) Ray to intersect with the elements
 * @param[in] node_coords (const std::vector<double>&) Packed nodal coordinates
 *            for all TRI6 elements in this node
 * @param[in] bvh_node_triangle_count (unsigned int) Number of TRI6 elements in this node
 *
 * @return (IntersectionOutput) Intersection data for all TRI6 elements in the node.
 */
IntersectionOutput intersect_bvh_tri6(const Ray& ray,
    const std::vector<double>& node_coords,
    const unsigned int bvh_node_triangle_count);
    
// ================================================================================
// Curved elements: Single-element intersections
// ================================================================================
// Return t at the intersection (or +infinity if none); also fill the geometric normal surface_normals_out
// and the parametric (xi, eta) at the hit.

/**
 * @brief Intersects a ray with a single QUAD8 element.
 *
 * Runs a Newton solver on the QUAD8 surface to find the intersection point,
 * returning the distance t, the geometric normal at the hit, and the parametric
 * coordinates (xi, eta) in [-1,1]^2.
 *
 * @param[in] ray (const Ray&) Ray to intersect with the element
 * @param[in] nodes (const std::array<EiVector3d, ElementNodeCount::QUAD8>&)
 *            Nodal coordinates of the QUAD8 element
 * @param[out] surface_normals_out (EiVector3d&) Geometric normal at the intersection
 * @param[out] xi_eta_out (Eigen::Vector2d&) Parametric coordinates (xi, eta) at the hit
 *
 * @return (double) Ray distance t to the intersection, or +infinity if no hit.
 */
double intersect_quad8(const Ray& ray,
    const std::array<EiVector3d, ElementNodeCount::QUAD8>& nodes,
    EiVector3d& surface_normals_out,
    Eigen::Vector2d& xi_eta_out);

/**
 * @brief Intersects a ray with a single QUAD9 element.
 *
 * Combines sub-triangle seeding and a damped Newton method on the QUAD9
 * surface to find a robust intersection point and associated parametric
 * coordinates.
 *
 * @param[in] ray (const Ray&) Ray to intersect with the element
 * @param[in] nodes (const std::array<EiVector3d, ElementNodeCount::QUAD9>&)
 *            Nodal coordinates of the QUAD9 element
 * @param[out] surface_normals_out (EiVector3d&) Geometric normal at the intersection
 * @param[out] xi_eta_out (Eigen::Vector2d&) Parametric coordinates (xi, eta) at the hit
 *
 * @return (double) Ray distance t to the intersection, or +infinity if no hit.
 */
double intersect_quad9(const Ray& ray,
    const std::array<EiVector3d, ElementNodeCount::QUAD9>& nodes,
    EiVector3d& surface_normals_out,
    Eigen::Vector2d& xi_eta_out);

/**
 * @brief Intersects a ray with a single TRI6 element.
 *
 * Uses a linear TRI3 sub-triangulation for initial guesses, followed by a
 * Newton iteration on the TRI6 surface, to find t and quadratic barycentric
 * coordinates (g, h) at the intersection.
 *
 * @param[in] ray (const Ray&) Ray to intersect with the element
 * @param[in] nodes (const std::array<EiVector3d, ElementNodeCount::TRI6>&)
 *            Nodal coordinates of the TRI6 element
 * @param[out] surface_normals_out (EiVector3d&) Geometric normal at the intersection
 * @param[out] uv (Eigen::Vector2d&) Triangle-relative parametric coordinates (g, h) at the hit
 *
 * @return (double) Ray distance t to the intersection, or +infinity if no hit.
 */
double intersect_tri6(const Ray &ray,
    const std::array<EiVector3d, ElementNodeCount::TRI6> nodes,
    EiVector3d &surface_normals_out,
    Eigen::Vector2d &uv);
    
// ================================================================================
// Ray-acceleration structure intersections
// ================================================================================

/**
 * @brief Intersects a ray with a single BLAS (mesh BVH).
 *
 * Traverses the BLAS tree for the given mesh, finds the closest intersected
 * element, and updates the output IntersectionOutput and HitRecord with
 * the corresponding intersection data.
 * 
 * Assumes that one BLAS can store only one mesh. This mesh can contain only:
 *  - One material type;
 *  - One element type;
 *  - One surface type (i.e., we can't mix textures and solid colours).
 *
 * @param[in] ray (const Ray&) Ray to trace through the BLAS
 * @param[in] mesh_bvh (const BLAS&) BLAS representing the mesh BVH
 * @param[out] intersection_record (HitRecord&) Hit record to populate with final intersection info
 * @param[in] inverse_direction (EiVector3d&) Precomputed inverse direction of the intersecting ray
 */
void intersect_BLAS(const Ray& ray,
    const BLAS& mesh_bvh,
    HitRecord& intersection_record,
    const EiVector3d& inverse_direction);

/**
 * @brief Intersects a ray with the TLAS (scene-level BVH).
 *
 * Traverses the TLAS to identify potentially intersected BLASes, then
 * descends into each relevant BLAS to find the closest hit across the
 * entire scene.
 *
 * @param[in] ray (const Ray&) Ray to trace through the scene
 * @param[in] scene_TLAS (const TLAS&) Top-level acceleration structure for the scene
 * @param[out] out_intersection_record (HitRecord&) Final hit record containing intersection details
 *
 * @return (bool) True if an intersection was found, otherwise false.
 */
bool intersect_TLAS(const Ray& ray,
    const TLAS& scene_TLAS,
    HitRecord& out_intersection_record);

#endif // RTINTERSECT_H