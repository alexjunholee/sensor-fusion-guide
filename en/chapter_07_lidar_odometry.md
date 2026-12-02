# Chapter 7. LiDAR Odometry and LIO

Camera-based VO and VIO (→ Chapter 6) estimate accurate trajectories in well-textured scenes. Yet because they rely on passive cameras operating in visible light, performance degrades in dark environments or under sudden illumination changes, and monocular geometry alone cannot observe metric scale directly. Switching the ego-motion problem to an active 3D sensor such as LiDAR alters these operating conditions. By measuring 3D surface coordinates directly via laser time-of-flight (ToF), LiDAR remains largely unaffected by ambient illumination changes. Instead, it is sensitive to weather such as rain or fog, surface reflectivity (glass or metal), and multipath reflections. Tracking sensor motion from consecutive 3D scans alone defines **LiDAR Odometry (LO)**, while coupling those scans with IMU measurements to compensate for motion distortion and rapid maneuvers defines **LiDAR-Inertial Odometry (LIO)**.

At the core of LiDAR odometry is **point cloud registration**: solving for the rigid-body transform $\mathbf{T} \in SE(3)$ that best aligns two consecutive point cloud scans. Although 3D geometry can appear simpler than 2D image matching, registration couples data association between points and surfaces, sensor noise modeling, nearest-neighbor search over tens of thousands of points, and intra-scan motion distortion compensation.

---

## 7.1 Point Cloud Registration Fundamentals

Given a source point cloud $\mathcal{P} = \{\mathbf{p}_i\}$ and a target point cloud $\mathcal{Q} = \{\mathbf{q}_j\}$, point cloud registration seeks the rigid-body transformation $\mathbf{T} \in SE(3)$ that minimizes an aggregate alignment residual:

$$\mathbf{T}^* = \underset{\mathbf{T} \in SE(3)}{\arg\min} \sum_i d(\mathbf{T} \cdot \mathbf{p}_i, \mathcal{Q})$$

Depending on whether $d(\cdot, \cdot)$ measures point-to-point distance, distance to a local tangent plane, or alignment of local surface distributions, registration splits into several ICP variants and probabilistic methods.

### 7.1.1 ICP Variants

**Point-to-Point ICP ([Besl & McKay, 1992](https://doi.org/10.1109/34.121791))**

The foundational Iterative Closest Point (ICP) algorithm measures Euclidean distance between each transformed source point and its nearest neighbor in the target cloud:

$$\mathbf{T}^* = \underset{\mathbf{T}}{\arg\min} \sum_i \left\|\mathbf{T} \cdot \mathbf{p}_i - \mathbf{q}_{c(i)}\right\|^2$$

where $c(i) = \arg\min_j \|\mathbf{T} \cdot \mathbf{p}_i - \mathbf{q}_j\|$ assigns closest-point correspondences. Because true point correspondences are unknown beforehand, ICP alternates between two steps until convergence:

1. **Correspondence search**: Transform every source point using the current pose estimate and look up its nearest neighbor in $\mathcal{Q}$, typically in $O(N\log N)$ time via a kd-tree.
2. **Closed-form alignment via SVD**: Holding those correspondences fixed, the optimal rigid-body transform has an exact closed-form solution. Subtract the two point-set centroids,

   $$\bar{\mathbf{p}} = \frac{1}{N}\sum_i \mathbf{p}_i, \quad \bar{\mathbf{q}} = \frac{1}{N}\sum_i \mathbf{q}_{c(i)}$$

   assemble the cross-covariance matrix,

   $$\mathbf{W} = \sum_i (\mathbf{p}_i - \bar{\mathbf{p}})(\mathbf{q}_{c(i)} - \bar{\mathbf{q}})^T$$

   take its Singular Value Decomposition $\mathbf{W} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^T$, and read off the optimal rotation and translation:

   $$\mathbf{R}^* = \mathbf{V} \text{diag}(1, 1, \det(\mathbf{V}\mathbf{U}^T)) \mathbf{U}^T, \quad \mathbf{t}^* = \bar{\mathbf{q}} - \mathbf{R}^*\bar{\mathbf{p}}$$

   Here $\det(\mathbf{V}\mathbf{U}^T) = 1$ yields $\mathbf{R}^* = \mathbf{V}\mathbf{U}^T$ directly, whereas $\det(\mathbf{V}\mathbf{U}^T) = -1$ flips the last column of $\mathbf{V}$ to rule out an improper reflection.

Despite its conceptual simplicity, point-to-point ICP runs into three practical pitfalls:

- **Plane sliding**: On flat surfaces, a tangential shift raises the fixed-correspondence objective, yet the next nearest-neighbor search re-associates each source point to a freshly adjacent target point. Across iterations, this re-association flattens the error surface along the plane and slows convergence.
- **Local minima**: Its alternating search settles easily into local minima when initial alignment is poor.
- **Discrete scan sampling**: Scans sampled from slightly different viewpoints rarely hit identical physical points, so the nearest neighbor is often only an approximate correspondence.

**Point-to-Plane ICP**

When scans capture walls, floors, or facades, penalizing distance along the local surface normal captures the underlying geometry far better than point-to-point proximity:

$$\mathbf{T}^* = \underset{\mathbf{T}}{\arg\min} \sum_i \left((\mathbf{T} \cdot \mathbf{p}_i - \mathbf{q}_{c(i)})^T \mathbf{n}_{c(i)}\right)^2$$

where $\mathbf{n}_{c(i)}$ is the surface normal at target point $\mathbf{q}_{c(i)}$. Projecting residuals onto $\mathbf{n}_{c(i)}$ ignores tangential offset along the surface so planes can glide smoothly into place, yielding noticeably faster convergence than point-to-point ICP in structured indoor and urban scenes. The trade-off is that point-to-plane ICP lacks a closed-form SVD step, requires iterative nonlinear optimization such as Gauss-Newton, and depends on reliable normal estimates.

Normals are typically estimated via local Principal Component Analysis (PCA) over each point's $k$-nearest neighborhood $\mathcal{N}(i)$:

$$\mathbf{C} = \frac{1}{k}\sum_{j \in \mathcal{N}(i)} (\mathbf{q}_j - \bar{\mathbf{q}})(\mathbf{q}_j - \bar{\mathbf{q}})^T$$

In the eigendecomposition $\mathbf{C} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^T$, points spreading across a flat surface exhibit large variance in two tangent directions and minimal variance perpendicular to the surface, so the eigenvector corresponding to $\lambda_{\min}$ defines the local surface normal.

### 7.1.2 GICP (Generalized ICP)

GICP ([Segal et al., 2009](https://doi.org/10.15607/RSS.2009.V.021)) folds point-to-point, point-to-plane, and plane-to-plane registration into a single probabilistic model. Rather than treating scans as dimensionless points or infinitely flat planes, GICP models every point as drawn from a local Gaussian distribution whose covariance $\mathbf{C}_i$ reflects local surface geometry, minimizing the Mahalanobis distance across combined covariances:

$$\mathbf{T}^* = \underset{\mathbf{T}}{\arg\min} \sum_i (\mathbf{T} \cdot \mathbf{p}_i - \mathbf{q}_{c(i)})^T (\mathbf{C}_i^{\mathcal{Q}} + \mathbf{R}\mathbf{C}_i^{\mathcal{P}}\mathbf{R}^T)^{-1} (\mathbf{T} \cdot \mathbf{p}_i - \mathbf{q}_{c(i)})$$

where $\mathbf{C}_i^{\mathcal{P}}$ and $\mathbf{C}_i^{\mathcal{Q}}$ denote the local surface covariances at the source and target points.

Geometrically, shaping these covariances recovers each classic ICP variant as a special case:

- On a planar surface, uncertainty is tiny along the normal and broad across the tangent plane, giving $\mathbf{C} = \mathbf{R}_s \text{diag}(\epsilon, 1, 1) \mathbf{R}_s^T$ with $\epsilon \ll 1$. Here the rotation matrix $\mathbf{R}_s$ aligns its first column with the normal ($\mathbf{R}_s \mathbf{e}_1 = \mathbf{n}$). Because the eigenvectors of $\mathbf{C}$ are the columns of $\mathbf{R}_s$, placing $\mathbf{n}$ in the first column assigns variance $\epsilon$ strictly along the normal, naturally yielding plane-to-plane registration.
- Setting $\mathbf{C}^{\mathcal{P}} = \mathbf{0}$ (with planar $\mathbf{C}^{\mathcal{Q}}$) collapses the metric to point-to-plane ICP, while setting $\mathbf{C}^{\mathcal{P}} = \mathbf{C}^{\mathcal{Q}} = \mathbf{I}$ recovers standard point-to-point ICP.

In its paper benchmarks, GICP demonstrates stronger accuracy and resilience to correspondence errors than both point-to-point and point-to-plane baselines, though real-world performance still depends on pose initialization, scan overlap, sampling density, and outlier filtering.

The Python pseudocode below implements the core GICP loop, precomputing local surface covariances, querying a target kd-tree, and running Gauss-Newton updates on $SE(3)$:

```python
# GICP core iteration pseudocode
def gicp(P, Q, T_init, max_iter=50, tol=1e-6):
    """
    P: source point cloud (N x 3)
    Q: target point cloud (M x 3)
    T_init: initial transformation (4 x 4)
    """
    T = T_init.copy()
    
    # Precompute local surface covariance for each point
    C_P = compute_local_covariances(P, k_neighbors=20)  # N x 3 x 3
    C_Q = compute_local_covariances(Q, k_neighbors=20)  # M x 3 x 3
    
    # Build target kd-tree
    tree = KDTree(Q)
    
    for iteration in range(max_iter):
        # 1. Transform source points
        P_transformed = apply_transform(T, P)
        
        # 2. Find closest-point correspondences
        distances, indices = tree.query(P_transformed)
        
        # 3. Gauss-Newton update
        H = np.zeros((6, 6))  # Hessian approximation
        b = np.zeros(6)       # gradient
        
        for i in range(len(P)):
            j = indices[i]
            residual = P_transformed[i] - Q[j]
            
            # Combined covariance (in the transformed frame)
            R = T[:3, :3]
            Sigma = C_Q[j] + R @ C_P[i] @ R.T
            Sigma_inv = np.linalg.inv(Sigma)
            
            # SE(3) Jacobian
            J = compute_se3_jacobian(T, P[i])  # 3 x 6
            
            # Accumulate
            H += J.T @ Sigma_inv @ J
            b += J.T @ Sigma_inv @ residual
        
        # 4. Compute and apply the increment
        xi = np.linalg.solve(H, -b)
        T = se3_exp(xi) @ T
        
        if np.linalg.norm(xi) < tol:
            break
    
    return T
```

### 7.1.3 NDT (Normal Distributions Transform)

Rather than matching discrete points via a kd-tree, [NDT (Biber & Strasser, 2003)](https://doi.org/10.1109/IROS.2003.1249285) represents the target scan as a spatial field of smooth local Gaussians. First, the target space is partitioned into a 3D voxel grid, and the points inside each occupied voxel $k$ are summarized by a Gaussian $\mathcal{N}(\boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$:

$$\boldsymbol{\mu}_k = \frac{1}{n_k}\sum_{i \in k} \mathbf{q}_i, \quad \boldsymbol{\Sigma}_k = \frac{1}{n_k-1}\sum_{i \in k} (\mathbf{q}_i - \boldsymbol{\mu}_k)(\mathbf{q}_i - \boldsymbol{\mu}_k)^T$$

Registration then maximizes the summed Gaussian likelihood of the transformed source points landing inside their corresponding target voxels:

$$\mathbf{T}^* = \underset{\mathbf{T}}{\arg\max} \sum_i \exp\left(-\tfrac{1}{2}(\mathbf{T} \cdot \mathbf{p}_i - \boldsymbol{\mu}_{k(i)})^T \boldsymbol{\Sigma}_{k(i)}^{-1} (\mathbf{T} \cdot \mathbf{p}_i - \boldsymbol{\mu}_{k(i)})\right)$$

Notice a subtle algebraic property: because NDT sums the raw Gaussian exponentials *without* taking a logarithm, points with huge residuals contribute nearly zero gradient and naturally saturate. Switching to a sum of log-likelihoods, i.e., minimizing the quadratic Mahalanobis sum

$$\sum_i (\mathbf{T} \cdot \mathbf{p}_i - \boldsymbol{\mu}_{k(i)})^T \boldsymbol{\Sigma}_{k(i)}^{-1} (\mathbf{T} \cdot \mathbf{p}_i - \boldsymbol{\mu}_{k(i)})$$

produces a different algorithm (voxel-based Mahalanobis ICP) where outlier leverage grows unboundedly. Practical NDT implementations preserve bounded outlier influence by mixing a uniform background distribution into each voxel Gaussian.

By replacing explicit nearest-neighbor queries with voxel lookups, NDT eliminates kd-tree traversal, suppresses distant outliers through its smooth saturating score, and lets voxel resolution trade convergence basin width against final precision. On the flip side, accuracy is sensitive to voxel size, and sparse voxels yield nearly singular, ill-conditioned covariances. Moreover, failure can be severe. In [Magnusson et al. (2008)](http://ais.informatik.uni-freiburg.de/3dmapping_ws_iros08/abstracts/magnusson.pdf), which compares ICP and NDT on the Kvarntorp mine dataset, NDT converged from larger initial pose errors than ICP. When registration failed, however, both translation and rotation diverged substantially and produced worse results than ICP.

Today, 3D NDT is widely used in localization modules that match scans against a prebuilt 3D prior map, such as Autoware's `ndt_scan_matcher`.

### 7.1.4 Convergence and Initialization Dependence

Every ICP, GICP, and NDT variant is a local optimizer: start outside its basin of convergence, and it will lock onto the wrong local minimum. Odometry pipelines therefore seed registration using one of four initialization strategies:

1. **Constant-velocity model**: extrapolate relative motion from the previous two scans. This is simple and requires no additional sensors, though the initial guess degrades under sudden braking or sharp turns.
2. **IMU integration**: integrate high-rate IMU angular velocity and acceleration across the inter-scan interval to obtain an accurate initial pose even during rapid rotation, a primary reason LIO is more robust than pure LO.
3. **Multi-resolution pyramids**: align coarse downsampled clouds or large voxels first to widen the convergence basin, then tighten resolution iteratively.
4. **RANSAC with 3D descriptors**: match geometric descriptors such as FPFH or SHOT inside RANSAC to estimate an initial transform. This helps in global registration without prior pose hints, though in frame-to-frame odometry where inter-scan motion is small, constant-velocity models or IMU integration are faster and more practical.

---

## 7.2 Feature-based LiDAR Odometry

ICP and GICP search a kd-tree for nearest neighbors across the entire scan at every iteration. Although accurate, processing tens of thousands to hundreds of thousands of LiDAR points per second imposes heavy computational cost, and unstable returns from foliage or rough terrain can corrupt alignment. Just as feature-based VO selects corners to reduce compute and noise together, **LOAM** extracts only geometrically distinctive edge and planar points from the 3D point cloud.

### 7.2.1 LOAM (Lidar Odometry and Mapping in Real-time)

[LOAM (Zhang & Singh, 2014)](https://doi.org/10.15607/RSS.2014.X.007) served as the prototype for numerous subsequent LiDAR odometry systems, including LeGO-LOAM, LIO-SAM, and A-LOAM.

Its combination of real-time execution and high accuracy rests on two design choices:

1. Instead of matching the entire scan, extract only geometrically distinctive **edge** and **planar** features to cut the point count drastically.
2. Split execution into two threads: a high-rate **odometry** thread that tracks coarse motion, and a lower-rate **mapping** thread that aligns scans to the accumulated map to suppress drift.

**Feature extraction**

Rather than computing full 3D neighborhoods, LOAM exploits the ring structure of a spinning LiDAR and evaluates 1D local smoothness (curvature) along each horizontal scan line:

$$c_i = \frac{1}{|\mathcal{S}_i| \cdot \|\mathbf{p}_i\|} \left\| \sum_{j \in \mathcal{S}_i} (\mathbf{p}_j - \mathbf{p}_i) \right\|$$

Here $\mathcal{S}_i$ collects left and right neighbors of $\mathbf{p}_i$ on the same scan ring (typically five on each side), and normalizing by range $\|\mathbf{p}_i\|$ keeps curvature values comparable across near and distant surfaces. Geometrically, if $\mathbf{p}_i$ lies on a flat surface, neighbor vectors on both sides cancel out and $c_i$ is small; at a sharp corner or pole, the neighbor sum points strongly off the line and $c_i$ spikes:

- **Edge features** ($c_i > c_{\text{thresh}}^e$): sharp corners, building edges, poles, and jump boundaries.
- **Planar features** ($c_i < c_{\text{thresh}}^p$): smooth walls, facades, and ground planes.

To keep features well distributed and geometrically stable, LOAM splits each scan line into four sectors and applies non-maximum suppression around already-chosen points. It also filters out two unstable cases based on beam-surface incidence geometry. First, it rejects surfaces nearly parallel to the laser beam, where grazing incidence relative to the laser ray rather than world horizontality yields noisy range returns. Second, it removes points straddling occlusion boundaries that vanish under small viewpoint shifts.

**Odometry module (~10 Hz)**

The high-rate odometry thread estimates frame-to-frame motion via scan-to-scan matching, assigning each feature type its natural geometric residual.

For an **edge point** $\mathbf{p}$ in the current scan, LOAM locates the nearest edge point $\mathbf{a}$ in the previous scan and a second edge point $\mathbf{b}$ on an adjacent scan ring. Two points from the same ring cannot span a vertical edge. Geometrically, the area of the parallelogram spanned by $(\mathbf{p}-\mathbf{a})$ and $(\mathbf{p}-\mathbf{b})$ divided by the base $\|\mathbf{a}-\mathbf{b}\|$ gives the exact perpendicular distance from $\mathbf{p}$ to line $\overline{\mathbf{ab}}$:

$$d_e = \frac{\|(\mathbf{p}-\mathbf{a}) \times (\mathbf{p}-\mathbf{b})\|}{\|\mathbf{a}-\mathbf{b}\|}$$

For a **planar point** $\mathbf{p}$, LOAM finds three nearby planar points $\mathbf{a}, \mathbf{b}, \mathbf{c}$ in the previous scan (two on the same ring and one on an adjacent ring) to span a local triangle $\triangle\mathbf{abc}$. Taking the scalar triple product against the triangle's cross-product normal and dividing by that normal's length yields the perpendicular point-to-plane distance:

$$d_p = \frac{(\mathbf{p}-\mathbf{a})^T \left((\mathbf{a}-\mathbf{b}) \times (\mathbf{a}-\mathbf{c})\right)}{\|(\mathbf{a}-\mathbf{b}) \times (\mathbf{a}-\mathbf{c})\|}$$

Summing squared edge and planar residuals over the scan yields a joint Levenberg-Marquardt objective for the inter-scan transform:

$$\mathbf{T}^* = \underset{\mathbf{T}}{\arg\min} \sum_{\mathbf{p} \in \mathcal{E}} d_e(\mathbf{T}\cdot\mathbf{p})^2 + \sum_{\mathbf{p} \in \mathcal{P}} d_p(\mathbf{T}\cdot\mathbf{p})^2$$

**Mapping module (~1 Hz)**

Scan-to-scan odometry runs fast, yet pairwise errors inevitably accumulate. At roughly 1 Hz, the mapping thread registers the undistorted sweep against a voxel-downsampled local map cube centered around the current pose, correcting odometry drift and inserting newly aligned features into the global map.

**Motion Distortion Compensation**

Unlike a global-shutter camera that captures an entire frame at a single instant, a spinning LiDAR takes the reciprocal of its rotation frequency to complete one sweep. At 10 Hz, for example, one scan spans roughly 100 ms. If the vehicle travels at 36 km/h (10 m/s) during those 100 ms, points at the start and end of the sweep are measured from sensor frames separated by 1 m. Aligning such a scan as a rigid body distorts both the map and the pose.

Because motion distortion grows with scan duration and sensor speed, each point must be mapped back to a common reference frame using its timestamp and the sensor trajectory across the sweep. Assuming constant angular and linear velocity within a scan, LOAM estimates the relative transform $\mathbf{T}_{s \to e}$ from scan start $t_s$ to end $t_e$ and interpolates intermediate poses at each point timestamp $t_k$. The original paper linearly interpolates the 6-DoF vector $[t_x, t_y, t_z, \theta_x, \theta_y, \theta_z]$; expressed on the Lie group $SE(3)$, this reads:

$$\mathbf{T}(t_k) = \text{Exp}\left(\frac{t_k - t_s}{t_e - t_s} \cdot \text{Log}(\mathbf{T}_{s \to e})\right)$$

Equation (5) of the original paper defines this transform via $\mathbf{p}_k = \mathbf{T}(t_k)\,\tilde{\mathbf{p}}_k$, so $\mathbf{T}(t_k)$ maps a point $\tilde{\mathbf{p}}_k$ in the scan-start frame into the moving LiDAR frame at time $t_k$. Consequently, transforming a point $\mathbf{p}_k$ measured at $t_k$ back to the scan-start (or end) reference frame to remove motion distortion requires multiplying by the inverse $\mathbf{T}(t_k)^{-1}$:

$$\mathbf{p}_k^{\text{corrected}} = \mathbf{T}(t_k)^{-1} \cdot \mathbf{p}_k$$

When an IMU is present, high-rate inertial integration replaces constant-velocity interpolation to handle rapid turns and accelerations far more accurately.

The Python sketch below summarizes LOAM's complete workflow across ring-wise feature extraction, 10 Hz scan-to-scan odometry, and 1 Hz scan-to-map refinement:

```python
# LOAM core pipeline pseudocode
class LOAM:
    def __init__(self):
        self.map_edge = VoxelMap(resolution=0.2)
        self.map_planar = VoxelMap(resolution=0.4)
        self.T_odom = np.eye(4)     # accumulated odometry transformation
        self.T_map = np.eye(4)      # mapping correction transformation
    
    def extract_features(self, scan):
        """Extract edge/planar features from a scan"""
        edge_points = []
        planar_points = []
        
        for scan_line in scan.lines:
            curvatures = []
            for i in range(5, len(scan_line) - 5):
                # Sum of vectors to 5 neighbors on each side, normalized by range
                diff = sum(scan_line[j] - scan_line[i] for j in range(i-5, i+6) if j != i)
                c = np.linalg.norm(diff) / (10 * np.linalg.norm(scan_line[i]))
                curvatures.append((c, i))
            
            # Split the scan line into 4 sectors for uniform extraction
            for sector in split_into_4(curvatures):
                sector.sort(reverse=True)  # sort by descending curvature
                
                n_edge, n_planar = 0, 0
                for c, idx in sector:
                    if c > EDGE_THRESH and n_edge < 2:
                        if not near_selected(idx, edge_points):
                            edge_points.append(scan_line[idx])
                            n_edge += 1
                
                sector.sort()  # sort by ascending curvature
                for c, idx in sector:
                    if c < PLANAR_THRESH and n_planar < 4:
                        if not near_selected(idx, planar_points):
                            planar_points.append(scan_line[idx])
                            n_planar += 1
        
        return edge_points, planar_points
    
    def odometry(self, edge_curr, planar_curr, edge_prev, planar_prev):
        """Scan-to-scan matching (10 Hz)"""
        T_relative = np.eye(4)
        tree_edge = KDTree(edge_prev)
        tree_planar = KDTree(planar_prev)
        
        for iter in range(25):
            residuals = []
            jacobians = []
            
            # Edge point-to-edge residuals
            for p in edge_curr:
                p_t = apply_transform(T_relative, p)
                _, idx = tree_edge.query(p_t, k=2)  # The real LOAM picks the two points from different scan lines
                a, b = edge_prev[idx[0]], edge_prev[idx[1]]
                
                d_e = point_to_line_distance(p_t, a, b)
                J_e = point_to_line_jacobian(T_relative, p, a, b)
                residuals.append(d_e)
                jacobians.append(J_e)
            
            # Planar point-to-plane residuals
            for p in planar_curr:
                p_t = apply_transform(T_relative, p)
                _, idx = tree_planar.query(p_t, k=3)  # The real LOAM uses two points on the same line + one on an adjacent line
                a, b, c = planar_prev[idx[0]], planar_prev[idx[1]], planar_prev[idx[2]]
                
                d_p = point_to_plane_distance(p_t, a, b, c)
                J_p = point_to_plane_jacobian(T_relative, p, a, b, c)
                residuals.append(d_p)
                jacobians.append(J_p)
            
            # LM update
            delta = levenberg_marquardt_step(residuals, jacobians)
            T_relative = se3_exp(delta) @ T_relative
            
            if np.linalg.norm(delta) < 1e-6:
                break
        
        self.T_odom = self.T_odom @ T_relative
        return self.T_odom
    
    def mapping(self, edge_curr, planar_curr):
        """Scan-to-map registration (1 Hz)"""
        # Extract the local map around the current position
        local_edge_map = self.map_edge.get_points_near(self.T_odom[:3, 3], radius=50.0)
        local_planar_map = self.map_planar.get_points_near(self.T_odom[:3, 3], radius=50.0)
        
        # Scan-to-map optimization (similar to odometry but against the map)
        T_correction = optimize_scan_to_map(edge_curr, planar_curr, 
                                            local_edge_map, local_planar_map)
        self.T_map = T_correction @ self.T_odom
        
        # Update the map
        self.map_edge.add_points(apply_transform(self.T_map, edge_curr))
        self.map_planar.add_points(apply_transform(self.T_map, planar_curr))
```

### 7.2.2 LeGO-LOAM

Tailored for ground vehicles on embedded compute such as the Jetson TX2, [LeGO-LOAM (Shan & Englot, 2018)](https://doi.org/10.1109/IROS.2018.8594299) refines LOAM with four targeted upgrades:

1. **Ground segmentation**: Each sweep is projected into a 2D range image to separate ground points from non-ground points, using an elevation angle threshold of 10° or less between adjacent laser rings in the open-source implementation. Ground points become planar features directly, isolating non-ground points for edge extraction.
2. **Point-cloud clustering**: Connected-component clustering on the non-ground range image discards small noisy clusters (leaves or clutter) before selecting stable structural features in ground-vehicle scenes.
3. **Two-stage LM optimization**: Rather than solving all 6 DoF simultaneously, LeGO-LOAM exploits the fact that ground planes primarily constrain vertical and tilt degrees of freedom $[t_z, \theta_{\text{roll}}, \theta_{\text{pitch}}]$, whereas vertical walls and edges primarily constrain horizontal translation and yaw $[t_x, t_y, \theta_{\text{yaw}}]$. Solving $[t_z, \theta_{\text{roll}}, \theta_{\text{pitch}}]$ from ground planar features first and $[t_x, t_y, \theta_{\text{yaw}}]$ from edge features second cuts computation time by roughly 35% in the original paper while maintaining accuracy.
4. **Pose-graph optimization**: Adds loop closure detection and pose-graph optimization, absent from original LOAM, to bound global drift over long trajectories.

### 7.2.3 Why the LOAM Family Has Endured

More than a decade after LOAM's debut, its core concepts continue to anchor LiDAR odometry systems such as LIO-SAM (2020) for four reasons:

1. **Geometric clarity**: Edge and planar primitives map cleanly onto the corners and planes dominating man-made environments such as buildings and roads.
2. **Computational efficiency**: Distilling tens of thousands of raw returns down to a few hundred or thousand features keeps registration real-time on CPU alone.
3. **Extensibility**: The LiDAR frontend plugs into IMU (LIO-SAM) or camera (LVI-SAM) estimators as a modular component. By contrast, pipelines such as KISS-ICP take a separate path, simplifying LiDAR-only ICP without adding other sensors.
4. **Robustness**: Curvature screening and incidence-angle filtering remove measurement noise and unstable boundary points before alignment. Note, however, that single-scan curvature is purely geometric and blind to motion: corners and planes on a passing vehicle still score as features, so dynamic object filtering requires a separate stage.

At the same time, LOAM carries two clear boundaries. Because curvature is computed along fixed concentric scan rings, it does not carry over directly to solid-state LiDARs with non-repetitive scan patterns, a limitation FAST-LIO2 avoids by removing feature extraction altogether. And in geometrically degenerate spaces such as flat open fields or long uniform tunnels, accuracy drops steeply regardless of whether features or raw points are used, because the environment itself lacks observation constraints.

---

## 7.3 Tightly-Coupled LiDAR-Inertial Odometry

Pure LiDAR odometry buckles under aggressive motion: scans warp faster than constant-velocity deskewing can track over the ~100 ms sweep, and rapid rotations push inter-scan displacement past the optimizer's convergence basin, destabilizing initial pose estimates. Just as monocular VO added an IMU to resolve scale and survive rapid rotation (→ §6.3), LiDAR pipelines evolved toward **tightly-coupled LIO**, fusing raw high-rate inertial measurements to handle aggressive maneuvers.

### 7.3.1 LIO-SAM

[LIO-SAM (Shan et al., 2020)](https://arxiv.org/abs/2007.00258) combines LOAM-style edge and planar feature registration with GTSAM factor-graph optimization, integrating LiDAR, IMU, optional GPS, and loop closures in a single estimator.

**Factor-graph-based integration**

LIO-SAM converts each sensor observation into a factor linking nodes in a global factor graph:

1. **IMU Preintegration Factor**: Following the on-manifold preintegration of Forster et al. (2017), inertial increments between consecutive keyframes constrain relative rotation, velocity, position, and IMU bias.
2. **LiDAR Odometry Factor**: LOAM-style edge and planar registration against a local keyframe submap supplies a relative `BetweenFactorPose3` linking consecutive keyframes.
3. **GPS Factor**: When a GPS measurement arrives and the estimated position covariance exceeds the GPS position covariance, the GPS coordinates are added as a unary position factor to bound drift. In tunnels or indoor areas where GPS is unavailable, the estimator continues using only LiDAR and IMU factors.
4. **Loop Closure Factor**: The original paper selects loop candidates via a simple proximity search for past keyframes near the current pose, then computes the relative transform between the two scans with ICP and adds it as a binary factor. It also notes that 3D place recognition such as Scan Context (→ §9.3.1) can replace this proximity search.

All four factor types enter a global pose graph solved incrementally in real time by GTSAM's iSAM2. Alongside this global graph, LIO-SAM maintains a lightweight auxiliary IMU odometry graph that is periodically reset from the global optimization, propagating states and estimating biases at IMU rates (several hundred Hz). Because every sensor observation enters as an independent factor module, auxiliary sensors are straightforward to add or remove.

**IMU-based de-skewing**

Information flows in both directions between the LiDAR and IMU. Before registration begins, IMU integration over the scan duration reconstructs per-point intermediate poses to deskew the sweep, while IMU preintegration supplies a tight initial guess for scan-to-submap matching. In return, the resulting LiDAR pose estimate anchors IMU integration drift and calibrates accelerometer and gyroscope biases.

**Keyframe-based efficiency**

To keep nearest-neighbor queries bounded as the trajectory grows, LIO-SAM matches each incoming sweep not against the entire global map, but against a local submap assembled from nearby or recently visited keyframes.

The GTSAM pseudocode below outlines how LIO-SAM inserts IMU preintegration, deskewed LiDAR odometry, optional GPS, loop closures, and bias random-walk factors before triggering an incremental iSAM2 update:

```python
# LIO-SAM factor graph construction pseudocode
import gtsam

class LIOSAM:
    def __init__(self):
        self.graph = gtsam.NonlinearFactorGraph()
        self.values = gtsam.Values()
        self.isam = gtsam.ISAM2()
        self.key_idx = 0
    
    def add_keyframe(self, lidar_scan, imu_data, gps_data=None):
        # 1. IMU Preintegration Factor
        preint = gtsam.PreintegratedImuMeasurements(self.imu_params, self.current_bias)
        for imu in imu_data:
            preint.integrateMeasurement(imu.acc, imu.gyro, imu.dt)
        
        imu_factor = gtsam.ImuFactor(
            X(self.key_idx - 1), V(self.key_idx - 1),
            X(self.key_idx), V(self.key_idx),
            B(self.key_idx - 1), preint
        )
        self.graph.add(imu_factor)
        
        # 2. LiDAR Odometry Factor
        # De-skewing with IMU
        deskewed_scan = self.deskew(lidar_scan, imu_data)
        
        # Feature extraction (LOAM-style)
        edge_pts, planar_pts = extract_features(deskewed_scan)
        
        # Scan-to-submap matching
        T_lidar = scan_to_map_match(edge_pts, planar_pts, self.local_map)
        
        lidar_factor = gtsam.BetweenFactorPose3(
            X(self.key_idx - 1), X(self.key_idx),
            T_lidar, self.lidar_noise
        )
        self.graph.add(lidar_factor)
        
        # 3. GPS Factor (if available)
        if gps_data is not None:
            gps_factor = gtsam.GPSFactor(
                X(self.key_idx), gps_data.position, self.gps_noise
            )
            self.graph.add(gps_factor)
        
        # 4. Loop Closure Factor
        loop_candidate = self.detect_loop(deskewed_scan)
        if loop_candidate is not None:
            T_loop = icp_align(deskewed_scan, loop_candidate.scan)
            loop_factor = gtsam.BetweenFactorPose3(
                X(loop_candidate.key_idx), X(self.key_idx),
                T_loop, self.loop_noise
            )
            self.graph.add(loop_factor)
        
        # Initial value (from IMU prediction)
        T_predict = preint.predict(self.current_state, self.current_bias)
        self.values.insert(X(self.key_idx), T_predict.pose())
        self.values.insert(V(self.key_idx), T_predict.velocity())
        self.values.insert(B(self.key_idx), self.current_bias)
        # Random-walk factor constraining the new bias variable. Without it the update still runs, but the bias loses its temporal constraint: each B(k) is fixed by a single IMU factor and the estimate jumps between keyframes
        self.graph.add(gtsam.BetweenFactorConstantBias(
            B(self.key_idx - 1), B(self.key_idx), gtsam.imuBias.ConstantBias(), self.bias_noise))
        
        # 5. iSAM2 incremental update
        result = self.isam.update(self.graph, self.values)
        self.graph.resize(0)
        self.values.clear()
        
        self.key_idx += 1
```

### 7.3.2 FAST-LIO / FAST-LIO2

Where LIO-SAM builds on LOAM feature extraction and factor graphs, [FAST-LIO2 (Xu et al., 2022)](https://doi.org/10.1109/TRO.2022.3141876) takes the opposite path on both counts. It abandons feature extraction altogether to register raw points directly onto the map, and replaces graph optimization with an Iterated Extended Kalman Filter (IEKF).

**1. Direct point registration (no feature extraction)**

Rather than hand-picking edge and planar corners along scan lines, FAST-LIO2 matches every incoming raw point $\mathbf{p}_k$ to the five nearest map points and fits a local tangent plane, minimizing the signed point-to-plane distance:

$$d_k = \mathbf{n}_k^T (\mathbf{T} \cdot \mathbf{p}_k - \mathbf{q}_k)$$

where $\mathbf{n}_k$ is the fitted plane normal and $\mathbf{q}_k$ is a point on that plane. Dropping feature extraction brings three immediate dividends:
- It preserves geometric information that rigid curvature thresholds throw away.
- It works agnostically across spinning LiDARs and non-repetitive solid-state scanners such as Livox, whose irregular scan patterns break ring-based curvature.
- Paired with an incremental tree structure, raw-point alignment still runs well within real-time budgets.

**2. ikd-Tree (Incremental k-d Tree)**

Registering raw scans directly against a growing map would choke a conventional static kd-tree, which must rebuild from scratch whenever points are inserted or pruned. FAST-LIO2 solves this with the **ikd-Tree**:

- **Point insertion**: Inserts new points incrementally in $O(\log N)$ time while keeping the existing tree intact.
- **Point deletion**: Uses lazy deletion by flagging outdated points rather than removing nodes immediately.
- **Dynamic re-balancing**: Partially rebuilds skewed subtrees using a scapegoat-tree strategy when insertions or deletions unbalance tree depth.
- **Box-range deletion**: Evicts distant map points outside the active sliding cube in bulk to bound memory growth.

As a result, map maintenance and nearest-plane lookup execute concurrently in real time.

**3. Iterated Extended Kalman Filter (IEKF)**

Because LiDAR point-to-plane observations are strongly nonlinear in rotation and translation, a single-shot EKF update linearizes at a rough prediction and leaves residual error behind. FAST-LIO2 instead uses an **Iterated EKF**, repeatedly re-evaluating the observation model and Jacobian $\mathbf{H}^{(k)}$ at each iterate $\hat{\mathbf{x}}^{(k)}$ while anchoring updates to the prior prediction $\hat{\mathbf{x}}^{-}$:

$$\hat{\mathbf{x}}^{(k+1)} = \hat{\mathbf{x}}^{-} + \mathbf{K}^{(k)} (\mathbf{z} - h(\hat{\mathbf{x}}^{(k)}) - \mathbf{H}^{(k)}(\hat{\mathbf{x}}^{-} - \hat{\mathbf{x}}^{(k)}))$$

with Kalman gain

$$\mathbf{K}^{(k)} = \mathbf{P}^{-} (\mathbf{H}^{(k)})^T (\mathbf{H}^{(k)} \mathbf{P}^{-} (\mathbf{H}^{(k)})^T + \mathbf{R})^{-1}$$

Iterations stop once state increments or residual reductions converge. Public FAST-LIO2 implementations cap the maximum iteration count at 4 in the code default and 3 in shipped launch files for speed, though the iterations needed for convergence depend on initial pose error and scene geometry. Algebraically, this iterated relinearization acts like a Gauss-Newton step around the propagated prior while carrying forward full filter covariance. FAST-LIO also exploits the fact that the point count $m$ far exceeds the state dimension $n$, using a Kalman gain matrix identity to sharply reduce the dimension of the inverted matrix.

**State vector**:

$$\mathbf{x} = [{}^G\mathbf{R}_I, {}^G\mathbf{p}_I, {}^G\mathbf{v}_I, \mathbf{b}_g, \mathbf{b}_a, {}^I\mathbf{R}_L, {}^I\mathbf{p}_L, \mathbf{g}]$$

The notation follows the original FAST-LIO2 paper: $G$ is the global frame defined by the initial IMU pose, $I$ is the IMU frame, and $L$ is the LiDAR frame. The left superscript marks the reference frame and the right subscript marks the target frame, so ${}^G\mathbf{R}_I$ is the IMU attitude expressed in $G$. Alongside rotation, position, velocity, and gyro and accelerometer biases, the state includes the LiDAR–IMU extrinsics ${}^I\mathbf{R}_L, {}^I\mathbf{p}_L$ and the gravity vector $\mathbf{g}$, allowing calibration offsets and gravity alignment to refine online during operation.

Under the authors' hardware and multi-line spinning and solid-state LiDAR datasets, the original FAST-LIO2 paper reports odometry and mapping rates up to 100 Hz. In practice, throughput depends strongly on scan point count, CPU performance, and local map size, so it should be remeasured on the target platform.

The C++ pseudocode below traces the FAST-LIO2 IEKF update loop from the predicted state through `ikd-Tree` plane lookup, point-to-plane Jacobian computation, iterated state and covariance updates, and map insertion:

```cpp
// FAST-LIO2 IEKF update pseudocode (C++)
struct State {
    Matrix3d R_GI;    // IMU -> world rotation (prefix notation G_R_I)
    Vector3d p_GI;    // IMU position in world
    Vector3d v_GI;    // IMU velocity in world
    Vector3d bg, ba;  // gyro/accel bias
    Matrix3d R_IL;    // LiDAR -> IMU rotation (prefix notation I_R_L)
    Vector3d p_IL;    // LiDAR origin expressed in the IMU frame
    Vector3d gravity; // gravity vector
};

void FASTLIO2::iterated_ekf_update(const PointCloud& scan, State& x, MatrixXd& P) {
    State x_predict = x;  // keep the prediction result
    MatrixXd K;  // reuse the Kalman gain of the final iteration outside the loop
    MatrixXd H;  // reuse the Jacobian of the final iteration outside the loop
    int n_valid = 0;
    
    for (int iter = 0; iter < MAX_ITER; iter++) {
        // 1. Transform points to the world frame using the current state
        PointCloud world_pts = transform_to_world(scan, x);
        
        // 2. For each point, find the nearest plane in the ikd-tree
        vector<Plane> planes = ikd_tree.find_nearest_planes(world_pts, k=5);
        
        // 3. Compute the observation Jacobians and residuals
        n_valid = 0;
        H.resize(scan.size(), STATE_DIM);
        VectorXd z(scan.size());
        
        for (int i = 0; i < scan.size(); i++) {
            if (!planes[i].valid) continue;
            
            Vector3d p_w = x.R_GI * (x.R_IL * scan[i] + x.p_IL) + x.p_GI;
            
            // Point-to-plane residual: the observation is 0 (point should lie on the plane)
            // z = 0 - h(x) = -d_k
            z(n_valid) = -planes[i].normal.dot(p_w - planes[i].center);
            
            // Jacobian: d(residual) / d(state_error)
            // ∂z/∂δθ_GI = n^T * [-(R_GI(R_IL*p + p_IL))×]
            // ∂z/∂δp_GI = n^T
            // ∂z/∂δθ_IL = n^T * R_GI * [-(R_IL*p)×]
            // ∂z/∂δp_IL = n^T * R_GI
            H.row(n_valid) = compute_jacobian(x, scan[i], planes[i]);
            n_valid++;
        }
        
        H.conservativeResize(n_valid, STATE_DIM);
        z.conservativeResize(n_valid);
        
        // 4. IEKF update
        MatrixXd S = H * P * H.transpose() + R_meas * MatrixXd::Identity(n_valid, n_valid);
        K = P * H.transpose() * S.inverse();
        
        VectorXd dx = K * (z - H * state_difference(x_predict, x));
        
        // 5. State correction (on-manifold): x^{(k+1)} = x^{-} ⊞ dx
        x = state_plus(x_predict, dx);
        
        // Check convergence
        if (dx.norm() < CONVERGENCE_THRESH) break;
    }
    
    // Covariance update
    MatrixXd I_KH = MatrixXd::Identity(STATE_DIM, STATE_DIM) - K * H;
    P = I_KH * P * I_KH.transpose() + K * R_meas * K.transpose();
    
    // Map update: insert the registered points into the ikd-tree
    PointCloud aligned = transform_to_world(scan, x);
    ikd_tree.insert(aligned);
}
```

### 7.3.3 Faster-LIO

While FAST-LIO2's `ikd-Tree` is already fast, traversing the tree in $O(\log N)$ time and rebalancing still incur overhead. [Faster-LIO (Bai et al., 2022)](https://doi.org/10.1109/LRA.2022.3152830) increases lookup speed by replacing the tree with **iVox**, an incremental hash-table-based voxel structure. Points are stored in sparse voxels queried via a spatial hash map, and local planes are fitted using approximate $k$-NN over only the query voxel and its neighbors (6, 18, or 26-neighborhoods). Because hash lookup runs in $O(1)$ constant time, latency drops relative to tree traversal.

### 7.3.4 Point-LIO

[Point-LIO (He et al., 2023)](https://doi.org/10.1002/aisy.202200459) pushes the FAST-LIO lineage to its temporal limit by updating the filter state **point by point** rather than waiting for an entire ~100 ms sweep to finish.

Conventional scan-based LIO integrates the IMU to deskew a sweep (→ §7.3.1), yet still lumps the entire 100 ms interval into a single batch update. That assumption breaks down when a drone flips violently or undergoes strong impacts with high angular velocity. Point-LIO instead interleaves high-rate IMU propagation and single-point EKF updates in exact chronological order, discretizing the continuous kinematics between IMU samples:

$$\frac{d}{dt}\mathbf{R} = \mathbf{R}[\boldsymbol{\omega}]_\times, \quad \frac{d}{dt}\mathbf{v} = \mathbf{R}\mathbf{a} + \mathbf{g}, \quad \frac{d}{dt}\mathbf{p} = \mathbf{v}$$

Every individual LiDAR return immediately triggers a state propagation and measurement update at its true timestamp, approximating a continuous-time filter. Because each point is registered directly at its acquisition state, motion distortion disappears implicitly without a separate deskewing stage, and in the authors' experiments tracking remained intact up to angular rates of 75 rad/s (roughly 4,300°/s). That fine-grained state estimate still remains subject to IMU noise, bias drift, and hardware clock synchronization accuracy. Moreover, computational load scales directly with point rate, so any runtime ratio relative to FAST-LIO2 depends on point cloud density, CPU, and configuration.

### 7.3.5 COIN-LIO

Geometric registration degenerates whenever a scene lacks surface variation along an axis (such as a long featureless concrete tunnel or a flat open plain), because every surface normal points toward the tunnel walls and leaves the travel direction unconstrained.

[COIN-LIO (Pfreundschuh et al., 2024)](https://arxiv.org/abs/2310.01235) addresses this geometric degeneracy by folding LiDAR return intensity directly into an iterated EKF. It projects laser intensity measurements into a 2D intensity image and filters the image to stabilize brightness across views. Next, it detects directions poorly constrained by point-to-plane geometry and selects complementary intensity patches whose photometric residuals fuse alongside IMU measurements and point-to-plane constraints. As long as surface reflectivity varies along the geometrically unobservable axis (such as lane markings or wall texture changes), intensity patches supply the missing positional constraint.

---

## 7.4 Continuous-Time LiDAR Odometry

Discrete-time registration assigns one pose per LiDAR sweep and relies on constant-velocity interpolation or IMU preintegration to model intra-scan motion. When an IMU is absent or velocity varies non-smoothly within a scan, continuous-time odometry parameterizes the sensor trajectory as a smooth function $\mathbf{T}(t)$ directly inside the optimization, letting every point's timestamp constrain the curve shape simultaneously.

### 7.4.1 CT-ICP

[CT-ICP (Dellenbach et al., 2022)](https://arxiv.org/abs/2109.12979) implements this continuous-time idea per sweep using **two poses**: a start pose $\mathbf{T}_s$ and an end pose $\mathbf{T}_e$. For each point timestamp $t_k \in [t_s, t_e]$, it uses the normalized time ratio $\alpha_k = \frac{t_k - t_s}{t_e - t_s}$ to interpolate rotation via spherical linear interpolation (slerp) and position via linear interpolation:

$$\mathbf{R}(t_k) = \text{slerp}(\mathbf{R}_s, \mathbf{R}_e, \alpha_k), \quad \mathbf{t}(t_k) = (1-\alpha_k)\mathbf{t}_s + \alpha_k\mathbf{t}_e$$

Rather than deskewing the scan beforehand under a fixed constant-velocity assumption, CT-ICP optimizes $\mathbf{T}_s$ and $\mathbf{T}_e$ jointly inside the point cloud registration loop while enforcing continuity across consecutive sweeps. This joint optimization refines the intra-scan trajectory itself. Because it solves motion distortion and registration together without an IMU, it is particularly useful on LiDAR-only platforms.

### 7.4.2 B-Spline-Based Trajectory Representation

For agile motion or asynchronous multi-sensor rigs, a piecewise-linear scan parameterization can be generalized to a smooth cumulative **B-spline** curve anchored by control poses $\{\mathbf{T}_i\}$:

$$\mathbf{T}(t) = \mathbf{T}_0 \prod_{i=1}^{k} \text{Exp}\left(\tilde{B}_i(t) \cdot \text{Log}(\mathbf{T}_{i-1}^{-1}\mathbf{T}_i)\right)$$

where $\tilde{B}_i(t)$ is the cumulative B-spline basis function; choosing a cubic B-spline makes the trajectory $C^2$-continuous (continuous up to the second derivative).

Representing $\mathbf{T}(t)$ as a B-spline brings three natural strengths. Querying poses and differentiating analytic velocities and accelerations at arbitrary timestamps handles asynchronous sensors such as 100 Hz IMU, 10 Hz LiDAR, and 30 Hz cameras directly. Spline degree tunes smoothness, though $C^2$ geometric continuity alone does not guarantee physical dynamic feasibility. Finally, local support ensures that adjusting one control pose only alters a bounded neighborhood.

The trade-offs are heavier optimization cost and sensitivity to knot spacing: knots spaced too densely overfit measurement noise, while overly sparse knots wash out rapid maneuvers. Kalibr uses this same B-spline parameterization for camera–IMU calibration (→ §3.4.2).

---

## 7.5 Solid-State LiDAR Specifics

Adoption of solid-state LiDARs (such as the Livox series) has grown rapidly because they eliminate the motor-driven spinning mirror or head of mechanical 360° LiDARs, cutting cost, size, and weight. Changing the hardware scan pattern changes the assumptions behind the software pipeline as well. The table below contrasts the physical properties of spinning and representative non-repetitive solid-state LiDARs:

| Property | Spinning (Velodyne, Ouster) | Solid-state (Livox) |
|------|--------------------------|---------------------|
| Scan pattern | Repetitive (same pattern every rotation) | Non-repetitive (petal / rose pattern) |
| FoV | 360° horizontal | Model-dependent (Mid-40 38.4° circular, Avia 70.4°×77.2°, Horizon 81.7°×25.1°) |
| Point density | Uniform | Accumulates over time, non-uniform |
| Price | High | Low |
| Size / weight | Large | Small |

**Impact of non-repetitive scanning on feature extraction**

Because LOAM-style curvature evaluates neighbors along a shared horizontal scan ring, solid-state sweeps break ring-based feature extraction immediately, since they lack fixed scan lines and fire beams along irregular petal-like trajectories. Adapting to them requires either computing spatial $k$-nearest-neighbor (KNN) local curvatures or skipping feature extraction altogether in favor of raw points.

**Why FAST-LIO2 is strong on solid-state**

This characteristic explains why FAST-LIO2 handles solid-state scan patterns cleanly. Unlike first-generation FAST-LIO, which relied on edge and planar features, FAST-LIO2 registers raw points directly without feature extraction, so it works unchanged across both spinning and non-repetitive scan patterns. When stationary or moving slowly, a non-repetitive sensor gradually fills in its narrow field of view over successive sweeps, and the `ikd-Tree` absorbs that progressive densification without discarding points. Meanwhile, tight IMU coupling stabilizes motion estimation across a narrower single-scan FoV.

That combination of compact form factor and non-repetitive scanning has made Livox sensors common on small drones and handheld scanners. Both the official FAST-LIO2 and Point-LIO repositories include a default configuration file (`avia.yaml`) for the Livox Avia. Even so, sensor selection should weigh field of view, maximum range, hardware time synchronization, and point distribution alongside unit cost and platform motion conditions.

---

## 7.6 Learning-Based LiDAR Odometry

Just as deep learning expanded its role in camera-based VO through differentiable bundle adjustment (such as DROID-SLAM, → §6.5), learning-based methods have also been developed in LiDAR odometry to regress relative poses from pairs of point clouds.

### 7.6.1 The DeepLO Family

Because raw 3D point clouds are irregular, early and mid-generation networks project sweeps into structured 2D range or surface representations before applying convolutions:

- **LO-Net** (Li et al., 2019): projects each LiDAR sweep onto a 2D range image for CNN pose regression, adding surface normal and dynamic-mask prediction as auxiliary tasks.
- **DeepLO** (Cho et al., 2020): feeds spherical vertex and normal maps into a CNN trained unsupervised via a geometry-aware loss modeled on point-to-plane ICP residuals.
- **PWCLO-Net** (Wang et al., 2021): adapts the Pyramid, Warping, and Cost-volume architecture from optical flow to hierarchical 3D point cloud odometry.

### 7.6.2 Current Limitations

Despite active research, end-to-end learned LiDAR odometry still trails classical geometric pipelines such as ICP and FAST-LIO2 for four structural reasons:

1. **Irregular data structure**: Unlike dense pixel grids, 3D point clouds are sparse, unordered sets, causing projection loss or resolution distortion when fed into 2D CNNs.
2. **Strong geometric baselines**: Unlike monocular images that lack metric depth, LiDAR sweeps already carry accurate 3D coordinates, so ICP, GICP, and NDT work reliably without training data whenever overlap and structure hold. Classical methods still struggle in repetitive geometry, dynamic objects, precipitation or dust, and low-overlap sweeps, where learning helps selectively via learned correspondence, dynamic-point masking, or uncertainty estimation.
3. **Scarcity of training data**: Large-scale LiDAR datasets with accurate trajectory ground truth remain far smaller than camera image datasets.
4. **Cross-sensor brittleness**: Networks trained on one scanner's channel count (such as 64 channels) and driving environment degrade sharply when sensor geometry, mounting angle, or terrain changes.

Consequently, deep learning currently delivers its highest payoff in auxiliary modules rather than replacing geometric optimization or IEKF at the odometry core. It powers place recognition (PointNetVLAD), global registration initialization (GeoTransformer, → §5.8.5), and semantic filtering of moving vehicles and pedestrians. Note that Scan Context, widely used for LiDAR loop closure in the same ecosystem, is a handcrafted descriptor built from geometric distributions rather than a learned model.

---

## 7.7 Simplified and Covariance-Aware LiDAR Registration (2023–2024)

Recent LiDAR odometry research has focused on refining the core bottlenecks of classical registration algorithms to maximize simplicity and generality, rather than adding complex feature extraction or heavy deep learning models.

[KISS-ICP (Vizzo et al., 2023)](https://arxiv.org/abs/2209.15397) focuses on plain point-to-point ICP without intricate feature classification or multi-sensor fusion. It combines constant-velocity motion compensation with an adaptive correspondence threshold tuned automatically to motion dynamics and a robust kernel. The paper reports trajectory accuracy comparable to complex pipelines across automotive, UAV, and handheld datasets using a single parameter set.

[MAD-ICP (Ferrari et al., 2024)](https://arxiv.org/abs/2405.05828) prioritizes reliable data matching and builds a PCA-based kd-tree to extract local planar geometry for point-to-plane registration. Across varied driving conditions, the paper reports performance comparable to domain-tuned systems without per-domain tuning.

[iG-LIO (Chen et al., 2024)](https://github.com/zijiechenrobotics/ig_lio) integrates GICP, which captures surface geometry more completely than point-to-plane residuals, into a tightly-coupled IEKF LIO framework. It pairs a voxel-based surface covariance estimator (VSCE) to reduce per-point covariance overhead with an incremental voxel map to lower nearest-neighbor lookup cost. Across both spinning and solid-state LiDAR datasets, the paper reports higher efficiency than Faster-LIO and accuracy on par with recent LIO methods under unchanged parameters.

Together, these three pipelines show that refining correspondence search and covariance estimation inside registration itself can cut tuning effort substantially.

---

## Summary

The table below summarizes the registration approach, estimator, sensor suite, and key characteristics of the main LiDAR odometry and LIO systems.

| System | Approach | Estimation | Sensors | Feature |
|--------|------|-----------|------|-----------|
| ICP/GICP/NDT | Registration | Iterative optimization | LiDAR only | Basic building block |
| LOAM | Feature-based | LM optimization | LiDAR only | Edge/planar feature, two-stage architecture |
| LeGO-LOAM | Feature-based | LM optimization | LiDAR only | Ground segmentation, lightweight |
| LIO-SAM | Feature-based | Factor graph (iSAM2) | LiDAR + IMU + GPS | Modular multi-sensor integration |
| FAST-LIO2 | Direct | IEKF | LiDAR + IMU | No feature extraction, ikd-Tree, paper reports up to 100 Hz |
| Point-LIO | Direct | Point-wise EKF | LiDAR + IMU | Per-point update, fast motion |
| COIN-LIO | Direct + intensity | IEKF | LiDAR + IMU | LiDAR intensity complements weak geometry |
| CT-ICP | Direct | Optimization | LiDAR only | Continuous-time motion model, no IMU needed |
| KISS-ICP | Direct (P2P) | Iterative optimization | LiDAR only | Adaptive threshold, single parameter set |
| MAD-ICP | Direct (P2Plane) | Iterative optimization | LiDAR only | PCA-based structural extraction, data-matching focus |
| iG-LIO | Direct (GICP) | IEKF | LiDAR + IMU | Incremental GICP, voxel covariance estimation |

Two distinct architectural lineages emerge from the table above. **LOAM (2014) → LeGO-LOAM (2018) → LIO-SAM (2020)** combines geometric feature extraction with factor-graph optimization. In contrast, **FAST-LIO (2021) → FAST-LIO2 (2022) → Point-LIO (2023)** drops feature extraction and registers raw points directly using fast spatial data structures and iterated Kalman filtering. Which family runs faster or achieves lower error depends on the LiDAR scan pattern, motion aggressiveness, map scale, hardware resources, and benchmark criteria.

Camera+IMU VIO (→ Chapter 6) and LiDAR+IMU LIO estimate ego-motion from visual texture and 3D geometry, respectively. Yet compensating for moments when an individual sensor fails (such as tunnels, rain or snow, and backlighting) requires uniting cameras, LiDAR, IMU, and GNSS within a single architecture. Deciding at what depth to couple these heterogeneous sensors (loosely, tightly, or ultra-tightly) and how to handle asynchronous latency and sensor degradation are the core questions of multi-sensor fusion (→ Chapter 8).
