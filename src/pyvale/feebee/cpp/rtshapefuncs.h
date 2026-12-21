// ================================================================================
// pyvale: the python validation engine
// License: MIT
// Copyright (C) 2025 The Computer Aided Validation Team
// ================================================================================

#ifndef RTSHAPEFUNCS_H
#define RTSHAPEFUNCS_H

// STD header files
#include <array>

// ray tracer header files
#include "rteigentypes.h"
#include "rtelemconstants.h"

namespace shapefuncs{

    // ================================================================================
    // Shape functions
    // ================================================================================

    /// One shape-function weight per node, in element connectivity order.
    template<ElementNodeCount Nodes>
    using ShapeWeights = Eigen::RowVector<double, Nodes>;

    /**
     * @brief Evaluates the nodal interpolation weights at a point on the reference element.
     *
     * @tparam Nodes Element type (QUAD4, QUAD8, QUAD9 or TRI6). TRI3 intersections
     *               already supply the three barycentric weights directly.
     * @param[in] xi First parent coordinate.
     * @param[in] eta Second parent coordinate.
     * @return A row vector of weights for interpolating nodal data.
     */
    template<ElementNodeCount Nodes>
    ShapeWeights<Nodes> compute_shape(double xi, double eta) = delete;

    /**
     * @brief Evaluates the bilinear QUAD4 shape functions.
     *
     * @param[in] xi First parent coordinate in [-1, 1].
     * @param[in] eta Second parent coordinate in [-1, 1].
     * @return Four corner weights, starting at (-1, -1) and proceeding anticlockwise.
     */
    template<>
    inline ShapeWeights<QUAD4> compute_shape<QUAD4>(double xi, double eta) {
        ShapeWeights<QUAD4> N;
        N[0] = 0.25 * (1.0 - xi) * (1.0 - eta);
        N[1] = 0.25 * (1.0 + xi) * (1.0 - eta);
        N[2] = 0.25 * (1.0 + xi) * (1.0 + eta);
        N[3] = 0.25 * (1.0 - xi) * (1.0 + eta);
        return N;
    }

    /**
     * @brief Evaluates the serendipity QUAD8 shape functions.
     *
     * @param[in] xi First parent coordinate in [-1, 1].
     * @param[in] eta Second parent coordinate in [-1, 1].
     * @return Four corner weights followed by the bottom, right, top and left midside weights.
     */
    template<>
    inline ShapeWeights<QUAD8> compute_shape<QUAD8>(double xi, double eta) {
        // Pre-compute squares
        const double xi2 = xi * xi;
        const double eta2 = eta * eta;
        
        // Shape functions (weights) for QUAD8
        ShapeWeights<QUAD8> N;
        // Corners
        N[0] = -0.25 * (1.0 - xi) * (1.0 - eta) * (1.0 + xi + eta); // Bottom left
        N[1] = -0.25 * (1.0 + xi) * (1.0 - eta) * (1.0 - xi + eta); // Bottom right
        N[2] = -0.25 * (1.0 + xi) * (1.0 + eta) * (1.0 - xi - eta); // Top right
        N[3] = -0.25 * (1.0 - xi) * (1.0 + eta) * (1.0 + xi - eta); // Top left
        // Mid-edges
        N[4] =  0.5 * (1.0 - xi2) * (1.0 - eta); // Bottom mid-edge
        N[5] =  0.5 * (1.0 + xi)  * (1.0 - eta2); // Right mid-edge
        N[6] =  0.5 * (1.0 - xi2) * (1.0 + eta); // Top mid-edge
        N[7] =  0.5 * (1.0 - xi)  * (1.0 - eta2); // Left mid-edge
        return N;
    }

    /**
     * @brief Evaluates the biquadratic QUAD9 shape functions.
     *
     * @param[in] xi First parent coordinate in [-1, 1].
     * @param[in] eta Second parent coordinate in [-1, 1].
     * @return Four corner weights, four midside weights in QUAD8 order and the centre weight.
     */
    template<>
    inline ShapeWeights<QUAD9> compute_shape<QUAD9>(double xi, double eta) {
        // Pre-compute squares
        const double xi2 = xi * xi;
        const double eta2 = eta * eta;
        
        // Shape functions (weights) for QUAD9
        ShapeWeights<QUAD9> N;
        // Corners
        N[0] =  0.25 * xi * (xi - 1.0) * eta * (eta - 1.0); // Bottom left
        N[1] =  0.25 * xi * (xi + 1.0) * eta * (eta - 1.0); // Bottom right
        N[2] =  0.25 * xi * (xi + 1.0) * eta * (eta + 1.0); // Top right
        N[3] =  0.25 * xi * (xi - 1.0) * eta * (eta + 1.0); // Top left
        // Mid-edges
        N[4] =  0.5 * (1.0 - xi2) * eta * (eta - 1.0); // Bottom mid-edge
        N[5] =  0.5 * xi * (xi + 1.0) * (1.0 - eta2);  // Right mid-edge
        N[6] =  0.5 * (1.0 - xi2) * eta * (eta + 1.0); // Top mid-edge
        N[7] =  0.5 * xi * (xi - 1.0) * (1.0 - eta2);  // Left mid-edge
        // Center node
        N[8] =  (1.0 - xi2) * (1.0 - eta2);
        return N;
    }

    /**
     * @brief Evaluates the quadratic TRI6 shape functions.
     *
     * @param[in] g Barycentric coordinate of corner 1, in [0, 1].
     * @param[in] h Barycentric coordinate of corner 2, in [0, 1 - g].
     * @return Corner weights in (1 - g - h, g, h) order, then weights for edges 0-1, 1-2 and 2-0.
     */
    template<>
    inline ShapeWeights<TRI6> compute_shape<TRI6>(double g, double h) {
        const double r = 1.0 - g - h;
        ShapeWeights<TRI6> N;

        N[0] = r * (2.0 * r - 1.0);  // N1
        N[1] = g * (2.0 * g - 1.0);  // N2
        N[2] = h * (2.0 * h - 1.0);  // N3
        N[3] = 4.0 * g * r;          // N4
        N[4] = 4.0 * g * h;          // N5
        N[5] = 4.0 * h * r;          // N6
    
        return N;
    }

    // ================================================================================
    // Jacobians (for intersections and shading normals)
    // ================================================================================

    /**
     * @brief Evaluates the surface Jacobian of a QUAD4 element.
     *
     * @param[in] xi First parent coordinate in [-1, 1].
     * @param[in] eta Second parent coordinate in [-1, 1].
     * @param[in] node_coords World-space node positions in element connectivity order.
     * @return A 3 x 2 matrix whose columns are the surface tangents dX/dxi and dX/deta.
     */
    inline Eigen::Matrix<double, 3, 2> get_face_jacobian(const double xi, const double eta,
        const std::array<EiVector3d, ElementNodeCount::QUAD4>& node_coords) {
        std::array<double, ElementNodeCount::QUAD4> dNdxi;
        dNdxi[0] = -0.25 * (1.0 - eta);
        dNdxi[1] =  0.25 * (1.0 - eta);
        dNdxi[2] =  0.25 * (1.0 + eta);
        dNdxi[3] = -0.25 * (1.0 + eta);

        std::array<double, ElementNodeCount::QUAD4> dNdeta;
        dNdeta[0] = -0.25 * (1.0 - xi);
        dNdeta[1] = -0.25 * (1.0 + xi);
        dNdeta[2] =  0.25 * (1.0 + xi);
        dNdeta[3] =  0.25 * (1.0 - xi);

        Eigen::Matrix<double, 3, 2> J = Eigen::Matrix<double, 3, 2>::Zero();
        for (int i = 0; i < ElementNodeCount::QUAD4; ++i) {
            J.col(0) += node_coords[i].transpose() * dNdxi[i];
            J.col(1) += node_coords[i].transpose() * dNdeta[i];
        }
        return J;
    }

    /**
     * @brief Evaluates the surface Jacobian of a QUAD8 element.
     *
     * @param[in] xi First parent coordinate in [-1, 1].
     * @param[in] eta Second parent coordinate in [-1, 1].
     * @param[in] node_coords World-space node positions in element connectivity order.
     * @return A 3 x 2 matrix whose columns are the surface tangents dX/dxi and dX/deta.
     */
    inline Eigen::Matrix<double, 3, 2> get_face_jacobian(double xi, double eta,
        const std::array<EiVector3d, ElementNodeCount::QUAD8>& node_coords) {
        
        std::array<double, ElementNodeCount::QUAD8> dNdxi;
        std::array<double, ElementNodeCount::QUAD8> dNdeta;

        // Pre-compute squares and intermediate terms
        const double xi2 = xi * xi;
        const double eta2 = eta * eta;

        // Derivatives with respect to xi
        dNdxi[0] = 0.25 * (eta - 1.0) * (-eta - 2.0 * xi);
        dNdxi[1] = 0.25 * (eta - 1.0) * (eta - 2.0 * xi);
        dNdxi[2] = 0.25 * (eta + 1.0) * (eta + 2.0 * xi);
        dNdxi[3] = 0.25 * (eta + 1.0) * (-eta + 2.0 * xi);
        dNdxi[4] = xi * (eta - 1.0);
        dNdxi[5] = 0.5 * (1.0 - eta2);
        dNdxi[6] = -xi * (eta + 1.0);
        dNdxi[7] = -0.5 * (1.0 - eta2);

        // Derivatives with respect to eta
        dNdeta[0] = 0.25 * (xi - 1.0) * (-2.0 * eta - xi);
        dNdeta[1] = 0.25 * (xi + 1.0) * (2.0 * eta - xi);
        dNdeta[2] = 0.25 * (xi + 1.0) * (2.0 * eta + xi);
        dNdeta[3] = 0.25 * (xi - 1.0) * (-2.0 * eta + xi);
        dNdeta[4] = -0.5 * (1.0 - xi2);
        dNdeta[5] = -eta * (xi + 1.0);
        dNdeta[6] = 0.5 * (1.0 - xi2);
        dNdeta[7] = eta * (xi - 1.0);

        Eigen::Matrix<double, 3, 2> J = Eigen::Matrix<double, 3, 2>::Zero();
        for (int i = 0; i < ElementNodeCount::QUAD8; ++i) {
            J.col(0) += node_coords[i] * dNdxi[i];
            J.col(1) += node_coords[i] * dNdeta[i];
        }
        return J;
    }

    /**
     * @brief Evaluates the surface Jacobian of a QUAD9 element.
     *
     * @param[in] xi First parent coordinate in [-1, 1].
     * @param[in] eta Second parent coordinate in [-1, 1].
     * @param[in] node_coords World-space node positions in element connectivity order.
     * @return A 3 x 2 matrix whose columns are the surface tangents dX/dxi and dX/deta.
     */
    inline Eigen::Matrix<double, 3, 2> get_face_jacobian(double xi, double eta,
        const std::array<EiVector3d, ElementNodeCount::QUAD9>& node_coords) {
        
        std::array<double, ElementNodeCount::QUAD9> dNdxi;
        std::array<double, ElementNodeCount::QUAD9> dNdeta;

        // Pre-compute squares and intermediate terms
        const double xi2 = xi * xi;
        const double eta2 = eta * eta;
        const double two_xi = 2.0 * xi;
        const double two_eta = 2.0 * eta;

        // Derivatives with respect to xi
        dNdxi[0] = 0.25 * eta * (eta - 1.0) * (two_xi - 1.0);
        dNdxi[1] = 0.25 * eta * (eta - 1.0) * (two_xi + 1.0);
        dNdxi[2] = 0.25 * eta * (eta + 1.0) * (two_xi + 1.0);
        dNdxi[3] = 0.25 * eta * (eta + 1.0) * (two_xi - 1.0);
        dNdxi[4] = -xi * eta * (eta - 1.0);
        dNdxi[5] = 0.5 * (1.0 - eta2) * (two_xi + 1.0);
        dNdxi[6] = -xi * eta * (eta + 1.0);
        dNdxi[7] = 0.5 * (1.0 - eta2) * (two_xi - 1.0);
        dNdxi[8] = -two_xi * (1.0 - eta2);

        // Derivatives with respect to eta
        dNdeta[0] = 0.25 * xi * (xi - 1.0) * (two_eta - 1.0);
        dNdeta[1] = 0.25 * xi * (xi + 1.0) * (two_eta - 1.0);
        dNdeta[2] = 0.25 * xi * (xi + 1.0) * (two_eta + 1.0);
        dNdeta[3] = 0.25 * xi * (xi - 1.0) * (two_eta + 1.0);
        dNdeta[4] = 0.5 * (1.0 - xi2) * (two_eta - 1.0);
        dNdeta[5] = -eta * xi * (xi + 1.0);
        dNdeta[6] = 0.5 * (1.0 - xi2) * (two_eta + 1.0);
        dNdeta[7] = -eta * xi * (xi - 1.0);
        dNdeta[8] = -two_eta * (1.0 - xi2);

        Eigen::Matrix<double, 3, 2> J = Eigen::Matrix<double, 3, 2>::Zero();
        for (int i = 0; i < ElementNodeCount::QUAD9; ++i) {
            J.col(0) += node_coords[i] * dNdxi[i];
            J.col(1) += node_coords[i] * dNdeta[i];
        }
        return J;
    }

    /**
     * @brief Evaluates the surface Jacobian of a TRI6 element.
     *
     * @param[in] g Barycentric coordinate of corner 1, in [0, 1].
     * @param[in] h Barycentric coordinate of corner 2, in [0, 1 - g].
     * @param[in] nodes World-space node positions in element connectivity order.
     * @return A 3 x 2 matrix whose columns are the surface tangents dX/dg and dX/dh.
     */
    inline Eigen::Matrix<double, 3, 2> get_face_jacobian(double g, double h,
        const std::array<EiVector3d, ElementNodeCount::TRI6>& nodes) {
        double r = 1.0 - g - h;
        // Derivatives of N wrt g and h
        double dNdu[6] = { -(4*r-1), 4*g-1, 0, 4*(r-g), 4*h, -4*h };
        double dNdv[6] = { -(4*r-1), 0, 4*h-1, -4*g, 4*g, 4*(r-h) };

        Eigen::Matrix<double, 3, 2> J = Eigen::Matrix<double, 3, 2>::Zero();
        for (int i = 0; i < ElementNodeCount::TRI6; ++i) {
            J.col(0) += nodes[i] * dNdu[i];
            J.col(1) += nodes[i] * dNdv[i];
        }
        return J;
    }
}

#endif // RTSHAPEFUNCS_H
