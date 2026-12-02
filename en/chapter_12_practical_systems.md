# Ch.12 — Practical Systems and Benchmarks

Preceding chapters examined core components such as sensor modeling, state estimation, odometry, place recognition, and spatial representations in isolation. On physical platforms such as autonomous vehicles, drones, and handheld mapping rigs, however, these modules do not operate independently; they run interlocked within a single pipeline under limited compute and power, strict latency bounds, and safety requirements. Because physical constraints and operational goals differ by platform, trade-offs diverge sharply across sensor configurations, fusion architectures, and optimization strategies. Once integrated, the field performance of the system must be verified with standardized benchmarks and evaluation metrics.

---

## 12.1 Platform-Specific System Design

### 12.1.1 Autonomous Driving

An autonomous vehicle's sensor system must be designed so that a single-sensor failure does not immediately lead to an accident. Even if one sensor fails, the system must detect the anomaly promptly and block faulty readings from propagating to downstream modules. Whether the vehicle continues driving after a fault or enters a minimal risk condition to come to a stop depends on its Operational Design Domain (ODD) and safety case. Co-locating sensors based on different physical principles allows another modality to fill the gap when one sensor degrades, while enabling routine cross-checks across sensor outputs.

#### Sensor Suite Configuration Examples

Which sensors and how many units a vehicle actually carries vary widely with redundancy requirements, cost, and perception architecture strategy.

- **Waymo** (5th generation): Carries 1 long-range LiDAR with a 360° field of view detecting beyond 300 m and 4 short-range perimeter LiDARs covering near-field blind spots at the four corners of the vehicle. Surrounding coverage comes from 29 cameras arranged with overlapping 360° fields of view, radar for velocity measurement, an IMU, GNSS, and wheel encoders. Waymo's announcement does not disclose the exact radar count.
- **[nuScenes](https://arxiv.org/abs/1903.11027) collection vehicle**: Equipped with 1 32-beam spinning LiDAR, 6 surround cameras for 360° coverage, 5 radars, an IMU, and GNSS.
- **Camera-centric production example**: An architecture built around multiple surround cameras and neural-network perception at the core of the pipeline. Because sensor combinations and radar fitment vary across vehicle generations, regional markets, and model years, any citation or comparison of a specific manufacturer's configuration must specify both the generation and the release period.

### 12.1.2 Production-Level Fusion Pipeline

The diagram below sketches the overall sensor-fusion flow in a production autonomous-driving stack. Arrows indicate only the primary direction of data flow; in production vehicle software, the modules interact much more tightly. Localization, for instance, runs in parallel with perception using GNSS, IMU, LiDAR, and wheel observations, and its ego-pose estimates are shared simultaneously by perception, prediction, and planning.

```
Sensor synchronization (HW trigger + PTP)
    ↓
[LiDAR processing]     [Camera processing]   [Radar processing]
- Motion compensation  - Object detection    - Doppler velocity
- Ground segmentation  - Semantic seg        - Long-range detection
- 3D object detection  - Lane detection
    ↓                      ↓                     ↓
         Late Fusion / Deep Fusion
    ↓
[Tracking & Prediction]
- Multi-object tracking (Kalman/JPDA)
- Trajectory prediction
    ↓
[Localization]
- HD map matching
- GNSS/IMU/LiDAR integration
    ↓
[Planning & Control]
```

Multi-sensor fusion architectures split into two main approaches depending on where the sensor outputs are combined:

- **Late fusion**: Each modality independently detects 3D bounding boxes, which are merged afterward via Non-Maximum Suppression (NMS), keeping only the highest-confidence box among overlapping detections. Clear module boundaries simplify development and debugging. Because only final per-sensor detections are combined, however, it is difficult to compensate for a target missed by one sensor using raw cues from another.

- **Deep fusion**: Intermediate sensor features are combined inside a neural network so the fusion mechanism itself is learned from data. Where and how features interact varies by model. [BEVFusion](https://arxiv.org/abs/2205.13542) (MIT) projects camera and LiDAR features onto a shared bird's-eye view (BEV) grid and combines them there. TransFusion instead initializes object queries from LiDAR BEV features and applies cross-attention to image features inside a transformer decoder. The network learns to compensate for one sensor's weaknesses using cues from another, at the cost of requiring large-scale labeled multi-sensor datasets for end-to-end training.

The pseudo-code below illustrates a typical deep-fusion computation flow that aligns and combines camera and LiDAR features on a shared BEV plane using an LSS (Lift-Splat-Shoot)-style scheme:

```python
# BEV Fusion conceptual diagram (pseudo-code)

def bev_fusion_pipeline(lidar_points, camera_images, calibrations):
    """
    Fusion pipeline that combines LiDAR and camera features in BEV space.
    """
    # 1. LiDAR → BEV feature
    # Voxelize the LiDAR points, process them with a 3D backbone, and
    # collapse the z axis to produce a BEV feature map
    lidar_voxels = voxelize(lidar_points, voxel_size=0.1)
    lidar_3d_features = sparse_3d_cnn(lidar_voxels)  # (X, Y, Z, C)
    lidar_bev = lidar_3d_features.max(dim='z')        # (X, Y, C)
    
    # 2. Camera → BEV feature
    # Extract features from each camera image and transform them
    # into BEV space via depth estimation
    camera_features = []
    for img, calib in zip(camera_images, calibrations):
        feat_2d = image_backbone(img)  # (H', W', C)
        depth_dist = depth_net(feat_2d)  # (H', W', D) — depth probability distribution
        
        # Lift: 2D feature to 3D (LSS scheme)
        feat_3d = outer_product(feat_2d, depth_dist)  # (H', W', D, C)
        
        # Splat: aggregate 3D features into BEV pillars
        feat_bev = splat_to_bev(feat_3d, calib)  # (X, Y, C)
        camera_features.append(feat_bev)
    
    camera_bev = sum(camera_features)  # sum BEV features across all cameras
    
    # 3. Fusion: concatenate or attention in BEV space
    fused_bev = concat_and_conv(lidar_bev, camera_bev)  # (X, Y, C')
    
    # 4. Detection head
    detections = detection_head(fused_bev)  # 3D bounding boxes
    
    return detections
```

### 12.1.3 Localization Stack

Autonomous-driving localization is typically structured into two layers to satisfy two distinct requirements: global initialization and fine registration.

1. **Global localization**: Correction-based GNSS such as RTK or PPP provides a coarse initial pose on the map. In urban canyons, however, signal reflections off tall buildings cause multipath errors of several meters, making GNSS alone insufficient for driving-grade precision.

2. **Map-relative localization**: Incoming LiDAR scans are registered against a pre-built HD point-cloud map via NDT or ICP. Given an accurate prior map, sufficient overlap between scan and map, distinct surrounding geometry, and an initial pose error within tolerance, scan matching estimates position accurately even where GNSS degrades. Whether centimeter-level accuracy is actually achieved, however, must be verified separately under the given map quality and operating conditions.

In deployed systems, the two layers are not kept separate. Instead, a factor graph combines short-term IMU prediction, LiDAR map registration, GNSS global anchors, and wheel-speed observations to estimate the optimal state $\mathbf{x}^*$ jointly:

$$\mathbf{x}^* = \arg\min \underbrace{f_{\text{IMU}}}_{\text{prediction}} + \underbrace{f_{\text{LiDAR}}}_{\text{map matching}} + \underbrace{f_{\text{GNSS}}}_{\text{global anchor}} + \underbrace{f_{\text{wheel}}}_{\text{velocity}}$$

---

## 12.2 Drones/UAVs

### 12.2.1 Visual-Inertial-Centric Systems

Unlike passenger vehicles, small drones face severe payload-weight and battery-power (SWaP) constraints. Because heavy, power-hungry LiDARs are difficult to carry, a lightweight, low-power camera–IMU pair has become the standard choice. Some drone platforms, however, do carry compact, lightweight LiDARs such as the Livox Mid-360. Compounding this budget constraint is mechanical vibration characteristic of rotorcraft: high-frequency propeller vibration couples directly into IMU measurements and inflates integration error, making hardware vibration-isolation mounts and software filtering jointly necessary.

Depending on the compute budget and whether a global map is reused, open-source VIO systems for drones are chosen from optimization-based, filter-based, or factor-recovery designs:
- **VINS-Mono/Fusion**: Tightly coupled nonlinear optimization widely used in integration with flight controllers such as PX4.
- **MSCKF/OpenVINS**: Filter-based estimators with a low computational footprint, suited to resource-constrained embedded boards.
- **Basalt**: Introduced nonlinear factor recovery in Usenko et al. (RA-L 2020), "Visual-Inertial Mapping with Non-Linear Factor Recovery," compressing and summarizing information extracted during VIO into nonlinear factors for reuse in global map optimization.

### 12.2.2 GPS-Denied Navigation

Indoors, inside tunnels, beneath dense forest canopy, or under jamming, a drone cannot rely on GPS signals. In such GPS-denied environments, autonomous flight strategies depend on whether prior maps or external infrastructure can be prepared in the workspace:

1. **VIO alone**: Navigates using onboard sensors without external aid. Because drift accumulates over time, feasible flight duration depends on maneuver dynamics, scene texture, calibration precision, loop-closure availability, and the system's allowable error budget.
2. **VIO + terrain matching**: Visual observations are matched against a pre-built terrain or building map (prior map) to bound accumulated drift.
3. **VIO + UWB**: UWB anchors are pre-deployed in the flight area, and range measurements to each anchor periodically correct drift.
4. **VIO + barometer**: Relative altitude estimated from air-pressure changes compensates for vertical drift. Because weather shifts, temperature changes, and propeller downwash (prop wash) introduce bias, however, the barometer must be fused with another altitude reference to maintain stable altitude.

### 12.2.3 Real-Time Constraints

For drone navigation, sensor sampling rates and the allowable end-to-end latency budget are determined by weighing peak angular acceleration, control-loop bandwidth, camera exposure time, and communication delay together. The IMU must be sampled fast enough to avoid aliasing and excessive integration error. Camera exposure time trades off motion blur at longer exposures against low-light noise at shorter ones, so it is tuned to the operating illumination and flight speed. Likewise, the latency budget from sensor input to state estimate is finalized through closed-loop control stability analysis and actual flight testing.

To handle high-speed maneuvers, another approach discards the scan frame altogether. **Point-LIO** (He et al., Advanced Intelligent Systems 2023) updates the state immediately as each individual LiDAR point arrives rather than waiting for a full scan to accumulate. Doing so avoids intra-scan motion distortion from vehicle motion during a sweep. In the paper's experiments, it achieved 4–8 kHz odometry output and maintained tracking through 75 rad/s rotations beyond the IMU's measurement range. It was also demonstrated in flight aboard a racing drone.

The code below concretizes a drone's tight compute budget alongside vibration, exposure, and motion-blur constraints as VIO configuration parameters and frame quality-filtering logic:

```python
class DroneVIOConfig:
    """Example VIO system configuration for drones."""
    
    # Sensor configuration
    camera_fps = 30
    camera_resolution = (640, 480)  # low resolution to reduce compute
    imu_rate = 400  # Hz
    
    # VIO parameters
    max_features = 150  # cap on number of features (compute)
    keyframe_interval = 5  # one keyframe every 5 frames
    sliding_window_size = 10  # optimization window size
    
    # Drone-specific settings
    gravity_magnitude = 9.81
    max_angular_velocity = 10.0  # rad/s — handle aggressive rotations
    motion_blur_threshold = 0.3  # drop heavily blurred frames
    
    # IMU noise (large values since drones vibrate heavily)
    gyro_noise_density = 0.004  # rad/s/sqrt(Hz)
    accel_noise_density = 0.05  # m/s^2/sqrt(Hz)
    gyro_random_walk = 0.0002   # rad/s^2/sqrt(Hz)
    accel_random_walk = 0.003   # m/s^3/sqrt(Hz)
    
    # Safety
    max_allowed_drift_m = 0.5   # warn if drift exceeds this value
    min_tracked_features = 20   # warn about tracking quality if below


def check_image_quality(image, angular_velocity, exposure_time):
    """
    Drone camera image quality check.
    Exclude heavily motion-blurred frames from VIO.
    """
    # Motion-blur estimate: angular velocity × exposure time × focal length
    blur_pixels = abs(angular_velocity) * exposure_time * 300  # approximate focal length
    
    if blur_pixels > 5.0:  # blur exceeds 5 pixels
        return False, f"Excessive motion blur: {blur_pixels:.1f} pixels"
    
    # Brightness check
    mean_brightness = image.mean()
    if mean_brightness < 20:
        return False, f"Too dark: mean={mean_brightness:.0f}"
    if mean_brightness > 240:
        return False, f"Too bright: mean={mean_brightness:.0f}"
    
    return True, "OK"
```

---

## 12.3 Handheld/Backpack Mapping

While drones focus on meeting strict flight-weight and power constraints, handheld and backpack-mounted mobile mapping rigs focus on building dense 3D maps as a human operator walks through the scene. These maps are used in architectural surveying, Building Information Modeling (BIM), and digital-twin applications.

### 12.3.1 SLAM as a Service

Commercial handheld and wearable mapping platforms commonly deployed in the field have the following characteristics:

- **Leica BLK2GO**: A handheld scanner that performs real-time SLAM while walking by combining LiDAR, IMU, and cameras. Because manufacturer accuracy figures are measured under specific scan lengths, loop-closure conditions, and validation procedures, whether a deployment meets project specifications must be verified separately against the criteria in §12.3.2.
- **NavVis VLX**: A wearable backpack rig with sensors mounted on the operator's chest and overhead. Per the VLX 3 datasheet, it carries two 32-channel LiDARs and four cameras, covering both indoor and outdoor sites.
- **GeoSLAM ZEB**: A representative handheld mobile mapping unit. Early models (ZEB1) mounted a 2D LiDAR on a spring so walking motion swept the beam across 3D space, whereas models from the ZEB-REVO onward rotate the scanner head directly with a motor.

Although none of these commercial products publishes its proprietary internal code, the conceptual pipeline below maps their workflow onto open-source methods that fill equivalent functional roles:

```
LiDAR + IMU → LIO (FAST-LIO2 or similar)
     ↓
Loop closure (Scan Context, etc.)
     ↓
Global optimization (iSAM2)
     ↓
Dense colorized point cloud (camera color overlaid)
     ↓
Post-processing (cloud cleanup, mesh generation)
```

### 12.3.2 Survey-Grade Mapping

For commercial surveying or facility-delivery mapping, contract specifications and validation procedures are established before scanning begins:

- **Absolute accuracy**: Horizontal and vertical error bounds and confidence levels are defined upfront, and results are verified against independent checkpoints placed on site and excluded from the optimization. Reference points are selected from GNSS, total station, or ground control points (GCPs) according to site conditions.
- **Relative accuracy**: Evaluates how consistently point-to-point distances and local geometry are preserved within the map, with loop closure and global optimization maintaining this internal consistency.
- **Point density**: Point spacing and allowable gaps are set by the size of the target structure and the intended deliverable; while 1 cm spacing is common on many projects, it is not a universal standard applied across all surveys.
- **Color quality**: Accurate HDR colorization demands tight hardware time synchronization and precise camera–LiDAR extrinsic calibration.

In walking-mapping deployments, three physical failure modes frequently arise for the sensor-fusion pipeline:

1. **Degenerate environments**: In spaces lacking geometric features, such as long corridors or empty rooms, LiDAR scan matching alone cannot constrain motion and drift grows rapidly. To avoid this, tightly coupled LiDAR–camera–IMU systems such as R3LIVE and FAST-LIVO2 combine visual texture and inertial measurements to compensate for the missing geometric constraints.
2. **Multi-story buildings**: Without GNSS, vertical (z-axis) drift accumulates as an operator climbs between floors. Revisiting the same floor allows loop closure to reduce much of the error, whereas single-pass routes with no loops require auxiliary vertical observations such as barometric cues, floor-height or floor-plan priors, or surveyed control points.
3. **Glass and mirrors**: LiDAR laser beams pass straight through glass panes or reflect off mirrors to generate virtual ghost points at nonexistent locations. Visual cues must therefore be used to supplement transparent or reflective surfaces, or reflection artifacts must be filtered out during post-processing.

---

## 12.4 Benchmarks & Evaluation

Once a sensor-fusion pipeline is built for a platform, its performance must be verified objectively. Quantifying trajectory accuracy, long-term drift accumulation, and robustness under harsh conditions requires shared datasets and clearly defined evaluation metrics.

### 12.4.1 Major Datasets

Representative benchmarks used for standardized comparisons in sensor-fusion and SLAM research break down by environment, platform, and sensor suite as follows:

| Dataset | Year | Environment | Sensors | Features |
|---------|------|-------------|---------|----------|
| **[KITTI](https://doi.org/10.1177/0278364913491297)** | 2012 | Outdoor (autonomous driving) | Stereo, LiDAR, GPS/IMU | 11 training + 11 test sequences for odometry evaluation |
| **[EuRoC](https://doi.org/10.1177/0278364915620033)** | 2016 | Indoor (MAV) | Stereo, IMU | VIO sequences in Machine Hall + Vicon Room |
| **[TUM-RGBD](https://doi.org/10.1109/IROS.2012.6385773)** | 2012 | Indoor | RGB-D | Kinect v1 visual-SLAM sequences and evaluation tools |
| **TUM-VI** | 2018 | Indoor + outdoor | Stereo, IMU | VIO benchmark. Diverse motion patterns |
| **[Hilti](https://arxiv.org/abs/2109.11316)** | 2021–2023 challenge editions | Construction sites | LiDAR, Camera, IMU | Industrial-environment-specific. Challenging conditions |
| **[HeLiPR](https://arxiv.org/abs/2309.14590)** | 2023 | Outdoor (urban) | 4 heterogeneous LiDARs, IMU, GNSS/INS | For inter-LiDAR place recognition research (Ouster OS2-128, Velodyne VLP-16, Livox Avia, Aeva Aeries II; no cameras) |
| **[nuScenes](https://arxiv.org/abs/1903.11027)** | 2020 | Outdoor (autonomous driving) | Camera, LiDAR, Radar, GPS/IMU | 1000 scenes, 23-class 3D annotations, 360° surround sensors |
| **Newer College** | 2020 | Outdoor (campus) | LiDAR, Camera, IMU | New College grounds, Oxford. Handheld collection, many loops |

Each dataset in the table has distinct strengths and caveats depending on its collection period and target platform:

- **KITTI**: Released in 2012 as a foundational autonomous-driving odometry and SLAM benchmark, providing Velodyne 64-channel LiDAR, stereo cameras, and GPS/IMU data. Because the data were collected in 2011, the sensor specifications are dated. Moreover, its ground truth relies on GPS/INS (OXTS RT3003), so reference trajectory errors can exceed the centimeter level in segments with poor satellite reception.
- **EuRoC**: A VIO benchmark collected with stereo cameras and an IMU mounted on a micro aerial vehicle (MAV), also used to evaluate ORB-SLAM3 and DROID-SLAM from Chapter 6. Precise ground truth was captured with a Vicon motion-capture system in the Vicon Room and a Leica laser tracker in the Machine Hall. The 11 sequences are graded into easy, medium, and difficult tiers.
- **Hilti**: A challenge dataset designed to test SLAM robustness on construction sites characterized by dust, low illumination, and frequent structural degeneracy. Because the challenge updated its sensor suite and evaluation rules each year from 2021 to 2023, reported numbers should always be checked against the corresponding year's paper and rules.
- **HeLiPR**: Released in 2023, this urban dataset was collected with two spinning LiDARs, a non-repetitive-scan LiDAR (Livox Avia), and an FMCW LiDAR (Aeva Aeries II) mounted simultaneously on a single vehicle. It is suited to inter-LiDAR place recognition across sensors with different scan patterns. The same route was driven repeatedly at roughly two-week intervals, including segments overlapping the earlier MulRan dataset.
- **Newer College**: Collected by walking across the New College, Oxford grounds with a handheld mapping rig. Revisiting the same courtyards multiple times makes it well suited to loop-closure testing, and the data preserve the pronounced motion typical of walking. For long-term appearance changes across seasons, datasets such as Boreas below are more appropriate.

Since 2022, follow-up benchmarks have pushed measurement precision further or targeted adverse weather and newer sensor modalities. [Hilti-Oxford](https://arxiv.org/abs/2208.09825) (2022) is a construction-site dataset used in the 2022 Hilti challenge, providing millimeter-level ground truth. [Boreas](https://arxiv.org/abs/2203.10168) (Burnett et al., IJRR 2023) repeatedly drove the same route year-round with LiDAR, radar, and cameras, capturing seasonal shifts as well as rain, snow, and night driving.

Meanwhile, [SNAIL Radar](https://arxiv.org/abs/2407.11705) (Huai et al., IJRR 2025) targets 4D radar SLAM. Across three platforms (handheld rig, e-bike, and SUV), it recorded 44 sequences in clear weather, at night, and in heavy rain around the Wuhan University campus and a highway with tunnels. The release also includes baseline evaluations of three radar odometry and three place-recognition methods.

### 12.4.2 Evaluation Metrics

Standard metrics for trajectory estimation accuracy divide into two complementary measures: ATE for global consistency and RPE for local drift accumulation.

**ATE (Absolute Trajectory Error)** quantifies the global positional discrepancy between the estimated trajectory and ground truth as an RMSE:

$$\text{ATE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} \| \text{trans}(\mathbf{T}_{\text{gt},i}^{-1} \cdot \mathbf{T}_{\text{est},i}) \|^2}$$

Because an estimated trajectory and ground truth may start in different coordinate frames or scales, the two trajectories are usually aligned before computing ATE. Which degrees of freedom are aligned depends on the physical quantities observable by the system and the benchmark protocol. For example, monocular cameras cannot observe absolute scale and are aligned with $\text{Sim}(3)$ to fit a scale factor as well, whereas stereo, LiDAR, and monocular–inertial systems recover metric scale and use only rigid $\text{SE}(3)$ alignment. Note, however, that the official KITTI odometry benchmark uses relative error over travel-distance segments instead of ATE, and cases such as the surveying checks in §12.3.2 skip alignment altogether and measure absolute error directly.

Using Umeyama's algorithm (1991), the optimal alignment transform $\mathbf{S}^*$ in the optimization problem below can be computed in closed form without iteration:

$$\mathbf{S}^* = \arg\min_{\mathbf{S} \in \text{Sim}(3)} \sum_i \| \mathbf{p}_{\text{gt},i} - \mathbf{S} \cdot \mathbf{p}_{\text{est},i} \|^2$$

**RPE (Relative Pose Error)** instead measures local pose accuracy between two timestamps separated by a fixed interval $\Delta$, gauging how fast drift accumulates without loop closure:

$$\text{RPE}(\Delta) = \sqrt{\frac{1}{M} \sum_{i=1}^{M} \| \text{trans}((\mathbf{T}_{\text{gt},i}^{-1} \mathbf{T}_{\text{gt},i+\Delta})^{-1} (\mathbf{T}_{\text{est},i}^{-1} \mathbf{T}_{\text{est},i+\Delta})) \|^2}$$

In the equation above, $\Delta$ is a frame-index offset: a short $\Delta$ exposes frame-to-frame odometry precision, whereas a long $\Delta$ reveals drift accumulated over that span. To evaluate over fixed travel-distance segments (such as 100–800 m in the KITTI benchmark) rather than frame counts, each start frame must first be paired with the end frame where cumulative travel distance reaches the target length.

When a system includes loop closure or relocalization, trajectory metrics are paired with **place recognition** retrieval metrics:
- **Recall@N**: The fraction of queries whose true location appears among the top-N retrieved candidates from the database. Because the first candidate alone must be correct, Recall@1 is the strictest operating point.
- **Precision-Recall curve**: The trade-off between retrieval precision and recall as the acceptance threshold varies.
- **AUC**: The area under the Precision-Recall curve, summarizing retrieval quality as a single scalar across thresholds.

The Python implementation below puts these definitions into code, covering Umeyama alignment in both SE(3) and Sim(3), per-frame ATE, and frame-interval translation and rotation RPE:

```python
import numpy as np
from scipy.spatial.transform import Rotation

def compute_ate(poses_gt, poses_est, align='se3'):
    """
    Compute Absolute Trajectory Error.
    
    Args:
        poses_gt: list of ground truth poses [(4, 4), ...]
        poses_est: list of estimated poses [(4, 4), ...]
        align: 'se3' or 'sim3'
        
    Returns:
        ate_rmse: ATE RMSE (meters)
        ate_per_frame: per-frame ATE (N,)
    """
    positions_gt = np.array([T[:3, 3] for T in poses_gt])  # (N, 3)
    positions_est = np.array([T[:3, 3] for T in poses_est])  # (N, 3)
    
    # Umeyama alignment
    if align == 'sim3':
        S, R, t = umeyama_alignment(positions_est, positions_gt, 
                                     with_scale=True)
        positions_aligned = S * (R @ positions_est.T).T + t
    else:  # se3
        _, R, t = umeyama_alignment(positions_est, positions_gt, 
                                     with_scale=False)
        positions_aligned = (R @ positions_est.T).T + t
    
    # Per-frame error
    errors = np.linalg.norm(positions_gt - positions_aligned, axis=1)
    
    ate_rmse = np.sqrt(np.mean(errors ** 2))
    
    return ate_rmse, errors


def compute_rpe(poses_gt, poses_est, delta=10):
    """
    Compute Relative Pose Error.
    
    Args:
        poses_gt: list of ground truth poses
        poses_est: list of estimated poses
        delta: evaluation interval (in frames)
        
    Returns:
        rpe_trans: RPE translation RMSE (meters)
        rpe_rot: RPE rotation RMSE (degrees)
    """
    trans_errors = []
    rot_errors = []
    
    for i in range(len(poses_gt) - delta):
        # Ground truth relative transform
        T_gt_rel = np.linalg.inv(poses_gt[i]) @ poses_gt[i + delta]
        
        # Estimated relative transform
        T_est_rel = np.linalg.inv(poses_est[i]) @ poses_est[i + delta]
        
        # Error
        T_error = np.linalg.inv(T_gt_rel) @ T_est_rel
        
        # Translation error
        trans_err = np.linalg.norm(T_error[:3, 3])
        trans_errors.append(trans_err)
        
        # Rotation error
        rot = Rotation.from_matrix(T_error[:3, :3])
        rot_err = np.linalg.norm(rot.as_rotvec()) * 180 / np.pi  # in degrees
        rot_errors.append(rot_err)
    
    rpe_trans = np.sqrt(np.mean(np.array(trans_errors) ** 2))
    rpe_rot = np.sqrt(np.mean(np.array(rot_errors) ** 2))
    
    return rpe_trans, rpe_rot


def umeyama_alignment(source, target, with_scale=True):
    """
    Umeyama alignment: compute the optimal similarity/rigid
    transform that aligns source to target.
    
    Args:
        source: (N, 3) source points
        target: (N, 3) target points
        with_scale: True for Sim(3), False for SE(3)
        
    Returns:
        scale: scale (1.0 if with_scale=False)
        rotation: (3, 3) rotation matrix
        translation: (3,) translation vector
    """
    n = source.shape[0]
    
    # Recenter
    mu_source = np.mean(source, axis=0)
    mu_target = np.mean(target, axis=0)
    
    source_centered = source - mu_source
    target_centered = target - mu_target
    
    # Covariance matrix
    sigma_source = np.sum(source_centered ** 2) / n
    H = (target_centered.T @ source_centered) / n
    
    # SVD
    U, D, Vt = np.linalg.svd(H)
    
    # Reflection correction
    d = np.linalg.det(U) * np.linalg.det(Vt)
    S = np.diag([1, 1, np.sign(d)])
    
    rotation = U @ S @ Vt
    
    if with_scale:
        scale = np.trace(np.diag(D) @ S) / sigma_source
    else:
        scale = 1.0
    
    translation = mu_target - scale * rotation @ mu_source
    
    return scale, rotation, translation
```

### 12.4.3 Difficulties of Fair Comparison

Comparing two algorithms solely by placing ATE and RPE numbers from papers or leaderboards side by side can easily mislead. Reading benchmark figures properly requires checking whether five experimental conditions match:

1. **Parameter tuning**: Even for the same algorithm, numbers vary substantially with feature counts, keyframe intervals, or noise covariance settings. Tuning conditions in the paper must be checked to see whether scores reflect dataset-specific overfitting or fixed parameters across all sequences.
2. **Hardware**: Claims of "real-time operation" are meaningless without specifying the compute platform. An algorithm running at 30 FPS on a desktop GPU and one meeting real-time bounds on a low-power embedded ARM board solve very different problems.
3. **Completeness**: Computing ATE only over surviving segments after losing tracking on difficult sections makes error appear artificially low. Trajectory error averages must therefore be reported alongside **completeness** (the fraction of the full sequence or frames tracked through to the end).
4. **Initialization**: VIO systems differ in initialization strategy and convergence time, so on sequences with little initial motion, delayed initialization or initialization failure can dictate the entire result.
5. **Whether loop closure is included**: Enabling loop closure and global optimization reduces ATE substantially, so pure odometry and SLAM systems must not be compared on the same footing. For example, DSO is pure odometry without loop closure, whereas LDSO adds loop closure to it, and ORB-SLAM3 can also be run with loop closure disabled via configuration. Comparisons must match the actual runtime configuration rather than judging by system name alone.

---

## 12.5 Open-Source Tool Guide

Practical sensor-fusion pipelines are rarely written from scratch. Combining vetted open-source tools across backend optimization, multi-sensor calibration, trajectory evaluation, and middleware integration is far more effective for both reliability and development speed.

### 12.5.1 Optimization Libraries

- **GTSAM** (Georgia Tech Smoothing and Mapping): A factor-graph nonlinear optimization library with iSAM2 incremental optimization built in. It provides a C++ core alongside official Python bindings (`gtsam`) and serves as the backend for many SLAM systems, including LIO-SAM. Mapping a problem's probabilistic structure directly onto a factor graph in code is intuitive. In addition, built-in factors such as IMU preintegration and `BetweenFactorPose3` support high development productivity.

The Python example below illustrates a typical GTSAM workflow that adds a prior factor, odometry factors, and a loop-closure factor to a single graph and solves incrementally with iSAM2:

```python
# GTSAM Python usage example (conceptual code)

import gtsam
import numpy as np

def simple_pose_graph_gtsam():
    """Simple pose graph optimization with GTSAM."""
    
    # Create the factor graph
    graph = gtsam.NonlinearFactorGraph()
    
    # Initial values
    initial = gtsam.Values()
    
    # Prior factor: fix the first pose
    prior_noise = gtsam.noiseModel.Diagonal.Sigmas(
        np.array([0.01, 0.01, 0.01, 0.01, 0.01, 0.01])  # (rx, ry, rz, tx, ty, tz)
    )
    graph.add(gtsam.PriorFactorPose3(
        0, gtsam.Pose3(), prior_noise
    ))
    initial.insert(0, gtsam.Pose3())
    
    # Odometry factors
    odom_noise = gtsam.noiseModel.Diagonal.Sigmas(
        np.array([0.05, 0.05, 0.05, 0.1, 0.1, 0.1])
    )
    
    # Pose 1: 1 m forward
    T_01 = gtsam.Pose3(gtsam.Rot3(), gtsam.Point3(1.0, 0.0, 0.0))
    graph.add(gtsam.BetweenFactorPose3(0, 1, T_01, odom_noise))
    initial.insert(1, gtsam.Pose3(gtsam.Rot3(), gtsam.Point3(1.0, 0.1, 0.0)))
    
    # Pose 2: 90-degree left turn + 1 m forward
    T_12 = gtsam.Pose3(
        gtsam.Rot3.Rz(np.pi / 2), 
        gtsam.Point3(0.0, 1.0, 0.0)   # translation is expressed in pose 1's frame, so forward after the turn is +y
    )
    graph.add(gtsam.BetweenFactorPose3(1, 2, T_12, odom_noise))
    initial.insert(2, gtsam.Pose3(
        gtsam.Rot3.Rz(np.pi / 2), 
        gtsam.Point3(1.0, 1.1, 0.0)
    ))
    
    # Loop closure: pose 2 → pose 0
    loop_noise = gtsam.noiseModel.Diagonal.Sigmas(
        np.array([0.1, 0.1, 0.1, 0.2, 0.2, 0.2])
    )
    T_20 = gtsam.Pose3(
        gtsam.Rot3.Rz(-np.pi / 2),
        gtsam.Point3(-1.0, 1.0, 0.0)   # pose2.between(pose0): from pose2 = (Rz(90°), (1,1,0)) back to the origin
    )
    graph.add(gtsam.BetweenFactorPose3(2, 0, T_20, loop_noise))
    
    # Optimize with iSAM2
    params = gtsam.ISAM2Params()
    isam = gtsam.ISAM2(params)
    isam.update(graph, initial)
    result = isam.calculateEstimate()
    
    # Print results
    for i in range(3):
        pose = result.atPose3(i)
        print(f"Pose {i}: x={pose.x():.3f}, y={pose.y():.3f}, "
              f"z={pose.z():.3f}")
    
    return result
```

- **Ceres Solver**: A general-purpose nonlinear least-squares optimization library developed by Google, serving as the backend for systems such as VINS-Mono. Built in C++, it is inconvenient to call directly from Python. On the other hand, it offers strong automatic differentiation support and lets users assemble problems by adding residual (cost function) blocks directly without a factor-graph abstraction.
- **g2o** (General Graph Optimization): A C++ graph-optimization library introduced by Kümmerle et al. (ICRA 2011). Built-in vertex and edge types such as `SE2`, `SE3`, and `Sim3` allow problems to be defined directly as graphs of vertices and (hyper-)edges. Whether g2o or GTSAM is faster depends on problem size, variable ordering, sparse linear solver, and build flags, so the choice should be made by benchmarking directly on the target problem.

A side-by-side comparison of the three libraries' architectures and features is summarized in §4.5.7.

### 12.5.2 Calibration Tools

- **Kalibr** (ethz-asl): The de facto standard for spatio-temporal calibration across camera–IMU, multi-camera, and multi-IMU rigs. Viewing an AprilGrid target, it models sensor trajectories with continuous-time B-splines to estimate extrinsics and time offsets jointly, though its ROS dependency makes installation and building nontrivial in modern environments.
- **OpenCalib** (2022): An integrated calibration toolkit for autonomous vehicles released by Shanghai AI Lab (arXiv 2205.14087). It provides dedicated tools per sensor pair, spanning camera intrinsics, LiDAR–camera, LiDAR–IMU, radar–camera, and LiDAR–LiDAR (see §3.8.3 for supported pairs and methods). It includes both target-based methods and targetless methods operating in natural scenes.
- **[direct_visual_lidar_calibration](https://arxiv.org/abs/2302.05094)** (Koide et al. 2023): Performs targetless LiDAR–camera extrinsic calibration by minimizing Normalized Information Distance (NID), an information-theoretic metric. It initializes correspondences with SuperGlue before refining via NID registration, operating single-shot from a single image and a single LiDAR point-cloud batch. For sparse spinning LiDARs, an accumulated point cloud across multiple scans is sometimes used as input.

### 12.5.3 Evaluation Tools

- **evo** (MH Grupp): A Python toolkit for trajectory evaluation that computes and plots ATE and RPE across TUM, KITTI, and EuRoC log formats via both CLI commands and a Python API.

For quick experiment checks from the shell, `evo_ape`, `evo_rpe`, and `evo_traj` handle alignment and plotting directly:

```bash
# evo usage examples
# Compute ATE
evo_ape tum groundtruth.txt estimated.txt -va --plot --plot_mode xz

# Compute RPE
evo_rpe tum groundtruth.txt estimated.txt -va --delta 100 --delta_unit f

# Compare two systems
evo_traj tum system_a.txt system_b.txt --ref groundtruth.txt -p --plot_mode xz
```

When integrating trajectory checks into automated benchmark suites or ablation scripts, the Python API exposes the same synchronization, alignment, and error statistics programmatically:

```python
# evo Python API usage example

from evo.core import metrics, sync
from evo.core.trajectory import PosePath3D, PoseTrajectory3D
from evo.tools import file_interface
import numpy as np
import copy

def evaluate_trajectory(gt_file, est_file, align=True):
    """
    Trajectory evaluation using evo.
    
    Args:
        gt_file: path to ground truth file (TUM format)
        est_file: path to estimated trajectory file
        align: whether to perform SE(3) alignment
    """
    # Load trajectories
    traj_gt = file_interface.read_tum_trajectory_file(gt_file)
    traj_est = file_interface.read_tum_trajectory_file(est_file)
    
    # Synchronize timestamps
    traj_gt, traj_est = sync.associate_trajectories(traj_gt, traj_est)
    
    # Compute ATE
    ate_metric = metrics.APE(metrics.PoseRelation.translation_part)
    
    if align:
        # Umeyama alignment
        traj_est_aligned = copy.deepcopy(traj_est)
        traj_est_aligned.align(traj_gt, correct_scale=False)   # align transforms in place; the return value is (R, t, s)
        ate_metric.process_data((traj_gt, traj_est_aligned))
    else:
        ate_metric.process_data((traj_gt, traj_est))
    
    stats = ate_metric.get_all_statistics()
    
    print(f"ATE RMSE: {stats['rmse']:.4f} m")
    print(f"ATE Mean: {stats['mean']:.4f} m")
    print(f"ATE Median: {stats['median']:.4f} m")
    print(f"ATE Max: {stats['max']:.4f} m")
    
    return stats


def compare_systems(gt_file, system_files, system_names):
    """Compare the ATE of multiple systems."""
    traj_gt = file_interface.read_tum_trajectory_file(gt_file)
    
    results = {}
    for name, est_file in zip(system_names, system_files):
        traj_est = file_interface.read_tum_trajectory_file(est_file)
        traj_gt_sync, traj_est_sync = sync.associate_trajectories(
            traj_gt, traj_est
        )
        
        traj_est_aligned = copy.deepcopy(traj_est_sync)
        traj_est_aligned.align(traj_gt_sync, correct_scale=False)
        
        ate = metrics.APE(metrics.PoseRelation.translation_part)
        ate.process_data((traj_gt_sync, traj_est_aligned))
        
        results[name] = ate.get_all_statistics()
    
    # Print comparison table
    print(f"{'System':<20} {'RMSE (m)':<12} {'Mean (m)':<12} {'Max (m)':<12}")
    print("-" * 56)
    for name, stats in results.items():
        print(f"{name:<20} {stats['rmse']:<12.4f} "
              f"{stats['mean']:<12.4f} {stats['max']:<12.4f}")
    
    return results
```

### 12.5.4 Other Essential Tools

Beyond optimization, calibration, and evaluation, four foundational tools handle sensor data collection as well as 3D processing and verification:

- **ROS 2** (Robot Operating System): The de facto standard middleware uniting sensor-fusion systems into a single runtime environment. It handles sensor-driver integration, timestamp and message synchronization, and inter-node communication, and most major open-source SLAM pipelines (including LIO-SAM, FAST-LIO2, and VINS-Mono) are distributed as ROS packages.
- **Open3D**: A 3D data-processing library with a C++ core and a Python API. It provides point-cloud, mesh, and TSDF data structures alongside core geometric algorithms such as ICP, RANSAC, and FPFH, as well as lightweight visualization.
- **CloudCompare**: Offers an interactive GUI for visually inspecting and editing large point clouds. It computes cloud-to-cloud (C2C) and cloud-to-mesh (C2M) error distances for verifying precision mapping results, and also supports registration, filtering, and downsampling.
- **COLMAP**: An open-source reconstruction tool implementing Structure-from-Motion (SfM) and Multi-View Stereo (MVS) pipelines. Because it reconstructs precise 3D structure from multi-view photographs alone, it is widely used in sensor fusion to estimate camera intrinsics accurately or generate reference maps for comparison.

---

These deployed architectures, benchmarks, and open-source tools all rest on geometric models and probabilistic estimation. Yet classical pipelines alone struggle when tasks require long-term operation in severely changing outdoor environments, acting on human natural-language instructions, or traversing high-speed maneuvers and adverse weather where frame cameras and LiDAR degrade. Extending those boundaries through foundation models, end-to-end learning, temporal spatial memory, and emerging sensors such as event cameras and 4D radar is the next step (→ Chapter 13).
