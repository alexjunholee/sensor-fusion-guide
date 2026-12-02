# Ch.1 — Why Sensor Fusion

To move through real-world environments, an autonomous vehicle, drone, or service robot must continuously determine its own pose and the surrounding structure. Yet no real-world sensor provides complete information under all conditions. Cameras falter when light is scarce, GNSS signals fluctuate between tall buildings, and integrating inertial sensors alone without external aiding causes large position drift within seconds. Because each sensor measures a different physical quantity and relies on a distinct operating principle, sensor fusion combines outputs across multiple sensors to fill in each other's gaps.

---

## 1.1 Limitations of a Single Sensor

A sensor's weaknesses stem not from vague underperformance, but from the physical principle it relies on. Examining what each sensor measures and where it breaks down clarifies why multiple sensors must be combined.

### Camera Limitations

**Illumination dependence.** Because a camera passively receives ambient light reflected off objects, image quality deteriorates sharply at night, inside tunnels, or against strong backlighting. Auto-exposure helps within limits, but once scene brightness exceeds the sensor's dynamic range, bright areas clip to saturation or dark areas fall into underexposure.

**Scale ambiguity.** Projecting a 3D scene onto a 2D image plane discards depth. For example, a 1 m object at 2 m and a 10 m object at 20 m project to the same image size. Because of this scale ambiguity, monocular visual odometry alone can recover trajectories only up to an arbitrary scale factor rather than true meters. Determining metric distance requires a stereo baseline, measurements from another sensor, or prior knowledge of object size.

**Textureless environments.** Along blank white walls, long uniform corridors, or featureless paved roads, extracting feature points and tracking them to the next frame becomes difficult. Direct visual odometry, which uses pixel intensities instead of keypoints, hits the same limit when photometric gradients are insufficient.

**Motion blur.** Rapid platform motion or sharp rotation blurs the image over the exposure window, degrading both keypoint extraction and matching.

### LiDAR Limitations

Unlike passive cameras, LiDAR (Light Detection And Ranging) actively emits laser pulses and measures time-of-flight to obtain accurate 3D range even in darkness, though it carries its own physical constraints.

**Absence of texture information.** While LiDAR captures 3D geometry clearly, it records almost no color or visual texture. Even though many units also record return intensity, it provides far less visual detail than a camera image. As a result, place recognition is difficult in geometrically repetitive spaces such as streets lined with similar buildings.

**Weather and environmental sensitivity.** Rain, fog, snow, or airborne dust scatters laser beams in mid-air, producing ghost points and shrinking effective range. Range measurements also become unstable on dark, light-absorbing targets or specular surfaces such as glass and metal.

**Low resolution and cost.** Mechanical spinning LiDARs range from 16 to 32 vertical channels in entry-level models, to 64 channels in the HDL-64E used in KITTI, and up to 128 channels in high-end models. Unit price rises steeply with channel count. Solid-state LiDARs without moving parts have lowered unit cost, at the expense of a narrower field of view (FoV).

### IMU Limitations

An inertial measurement unit (IMU) is a proprioceptive sensor that measures the acceleration and angular velocity of the body it is mounted on at high rates (100 Hz–1 kHz). While independent of external conditions and lighting, measurement errors accumulate rapidly during integration.

**Drift.** Integrating IMU acceleration and angular velocity to obtain velocity and position integrates sensor biases and noise as well. A constant accelerometer bias creates a position error term proportional to $t^2$, and the approximate magnitude of position error can be estimated as:

$$\delta \mathbf{p}(t) \approx \frac{1}{2} \mathbf{b}_a \, t^2 + \frac{1}{\sqrt{3}} \sigma_a \, t^{3/2}$$

where $\mathbf{b}_a$ is the accelerometer bias and $\sigma_a$ is the acceleration noise density. Even a bias of $0.01\,\text{m/s}^2$ yields a position error of 0.5 m after 10 seconds. However, actual drift rates vary widely with sensor grade, thermal compensation, initialization, motion profile, and the availability of external aiding. It is therefore difficult to assign a uniform position error bound for a given number of seconds or minutes from IMU grade alone.

**Absence of an absolute reference.** An IMU measures angular velocity and specific force (acceleration minus gravity). Because both quantities capture rates of change in motion, even highly accurate integration yields only position and attitude relative to the starting point; global position and absolute heading must come from an external reference. When the accelerometer reliably senses the direction of gravity, as during stationary intervals, roll and pitch can be aligned. By contrast, yaw cannot be determined by an IMU alone and requires external observations such as a magnetometer, GNSS course, or alignment against a camera or LiDAR map.

### GNSS Limitations

A Global Navigation Satellite System (GNSS) provides global position anywhere outdoors under an open sky. In autonomous driving and urban robotics, however, satellite reception, update rate, and standalone positioning accuracy impose clear limits.

**Obstructed environments.** Indoors, inside tunnels, or beneath tall buildings in dense urban canyons, satellite signals are blocked or bounce off building walls via multipath propagation, easily introducing tens of meters of position error.

**Update rate.** GNSS receivers typically output fixes at 1–10 Hz, which is too slow to track agile platform motion in real time.

**Precision limits.** Standalone positioning with a single receiver remains accurate only to a few meters. Real-Time Kinematic (RTK) processing improves accuracy to the centimeter level, but requires correction data from a base station and takes time for the initial solution to converge.

### Complementarity of Sensor Limitations

Comparing these four core sensors side by side reveals a clear pattern: nearly every weakness in one modality is offset by a strength in another.

| Property | Camera | LiDAR | IMU | GNSS |
|------|--------|-------|-----|------|
| Absolute position | ✗ | ✗ | ✗ | ✓ |
| Relative motion (short-term) | ✓ | ✓ | ✓ | ✗ |
| Relative motion (long-term) | △ (drift) | △ (drift) | ✗ (diverges) | ✓ |
| High-frequency motion capture | ✗ | ✗ | ✓ | ✗ |
| Illumination independence | ✗ | ✓ | ✓ | ✓ |
| Weather robustness | △ | △ | ✓ | ✓ |
| 3D geometric information | △ (depth ambiguous) | ✓ | ✗ | ✗ |
| Texture / semantic information | ✓ | ✗ | ✗ | ✗ |
| Indoor operation | ✓ | ✓ | ✓ | ✗ |
| Cost | Low | High | Medium–Low | Medium |

No single sensor fills every row of this table with `✓`. Cameras capture rich color and texture but struggle with depth and illumination, while LiDAR measures 3D geometry accurately but is expensive and lacks texture. IMUs handle high-frequency motion well but drift quickly, whereas GNSS provides global coordinates yet drops out indoors and in urban canyons. Ultimately, the core problem is how to combine sensors governed by different physical principles.

---

## 1.2 Taxonomy of Sensor Fusion

Depending on how each sensor contributes information relative to the others, sensor fusion falls into three categories: complementary, competitive, and cooperative fusion.

### Complementary Fusion

Complementary fusion pairs sensors that measure different physical quantities so each observes a distinct part of the full state. Combining them makes state components observable that remain unobservable to either sensor alone.

**Representative example: Camera + IMU (Visual-Inertial Odometry, VIO)**

- The camera tracks relative 6-DoF pose changes well, yet lacks metric scale in a monocular setup and loses feature tracks under fast motion.
- The IMU measures acceleration and angular velocity at high rate to bridge fast motion between camera frames. Under sufficient motion excitation, metric acceleration combines with visual geometric constraints to resolve unknown scale, and the accelerometer also provides the direction of gravity.
- Conversely, visual observations from the camera periodically bound the drift accumulated during IMU integration.

**Representative example: GNSS + IMU**

- GNSS outputs global positions at 1–10 Hz, while the IMU tracks relative motion at hundreds of Hz.
- When satellite signals drop out inside a tunnel, IMU integration continues navigation; once GNSS returns outside, accumulated inertial drift is corrected immediately.

### Competitive Fusion

Competitive fusion deploys multiple sensors measuring the same physical quantity to increase fault tolerance and reduce estimation variance.

**Representative example: multi-camera systems**

- Two forward-facing cameras independently track visual features across overlapping scenes.
- If one lens is occluded, fouled, or fails outright, the remaining camera keeps the system operational.
- Combining both independent estimates reduces variance below what either camera achieves individually.

**Statistical foundation.** Suppose two sensors produce unbiased, independent Gaussian observations of the same quantity, $z_1 \sim \mathcal{N}(\mu, \sigma_1^2)$ and $z_2 \sim \mathcal{N}(\mu, \sigma_2^2)$. Weighting each measurement by its inverse variance yields the minimum-variance estimate:

$$\hat{\mu} = \frac{\sigma_2^2 z_1 + \sigma_1^2 z_2}{\sigma_1^2 + \sigma_2^2}, \quad \sigma_{\text{fused}}^2 = \frac{\sigma_1^2 \sigma_2^2}{\sigma_1^2 + \sigma_2^2}$$

If the two measurements are indeed independent and their variances are known accurately, the fused variance satisfies $\sigma_{\text{fused}}^2 < \min(\sigma_1^2, \sigma_2^2)$, making the combined estimate always more accurate than either sensor alone. Conversely, if the measurements share common error sources and become correlated, or if the variances are underestimated, this inequality breaks down. This expression is identical to the Kalman filter update step for a single scalar observation.

**Representative example: multi-LiDAR systems**

Mounting multiple LiDAR units around a vehicle widens total FoV and provides repeated observations of the same objects in overlapping regions. How many units to mount and where to place them depend on target detection range, body occlusion, cost, and fault-tolerance requirements.

### Cooperative Fusion

Cooperative fusion combines raw data from different sensors to produce new physical quantities or representations that no single sensor could extract on its own.

**Representative example: Stereo Vision**

- Two camera images yield the difference in projected location of the same 3D point, namely disparity.
- Using disparity and the distance between the two cameras (the baseline), triangulation computes depth. Two cameras cooperate to recover the depth lost by a single camera.

**Representative example: Camera + LiDAR → colored point cloud**

- 3D LiDAR points are projected onto camera images to attach color information to each point.
- The resulting colored point cloud stores both LiDAR's accurate geometry and the camera's texture in a single data structure. Systems such as [R3LIVE (Lin et al., 2022)](https://arxiv.org/abs/2109.07982) perform this fusion in real time.

**Representative example: Radar + Camera → adverse-weather perception**

- Overlaying camera imagery onto relative velocity measured directly by radar via the Doppler effect identifies both the velocity and class of moving objects even in rain or fog.

In real robotics systems, all three categories coexist on a single platform. For example, an autonomous vehicle binds cameras and LiDAR into a colored point cloud (cooperative), runs VIO with a camera and IMU (complementary), and overlaps multiple LiDARs to eliminate blind spots (competitive).

While this classification distinguishes *what information* sensors exchange, designing an actual software pipeline depends equally on *where in the pipeline* their data are combined.

---

## 1.3 Classification by Coupling Level

Fusion architectures fall into three levels depending on where sensor data enter the estimation pipeline. Systems can merge the final outputs computed by each sensor module at the top, or integrate measurements deep inside internal tracking loops at the signal level. Moving the fusion point lower reduces information loss, while increasing implementation complexity and inter-module coupling.

### Loosely Coupled

In a loosely coupled architecture, each sensor runs an independent subsystem to compute its own estimate, and only those outputs are merged by a top-level fusion module.

```
Sensor A → [Subsystem A] → Estimate A ─┐
                                        ├─→ [Fusion] → Final estimate
Sensor B → [Subsystem B] → Estimate B ─┘
```

**Representative example: Independent VO + independent LiDAR odometry → EKF fusion**

Visual odometry and LiDAR odometry compute 6-DoF poses independently with their own algorithms, and an EKF layered on top merges both pose estimates into the final trajectory.

**Advantages:**
- **Modularity**: individual subsystems can be built, validated, and swapped out independently.
- **Simplicity**: because the fusion stage handles low-dimensional inputs, its design stays relatively straightforward.
- **Partial failure isolation**: if one pipeline stalls or fails, the fusion node can fall back on the surviving subsystems.

**Disadvantages:**
- **Information loss**: compressing raw measurements into summary poses discards fine-grained detail, such as per-feature uncertainties.
- **Double counting**: when separate subsystems ingest the same upstream signal (for example, shared IMU readings), their outputs become correlated; ignoring that correlation causes overconfident covariance estimates.
- **Suboptimality**: unless intermediate outputs form sufficient statistics or carry full cross-covariances, accuracy lags behind an estimator that processes raw measurements jointly.

### Tightly Coupled

To avoid the information loss and double counting of loose coupling, raw measurements from all sensors must enter a single estimator directly without passing through intermediate estimates.

```
Sensor A → raw measurement A ─┐
                                ├─→ [Single Estimator] → Final estimate
Sensor B → raw measurement B ─┘
```

**Representative example: [VINS-Mono (Qin et al., 2018)](https://arxiv.org/abs/1708.03852)**

VINS-Mono combines camera feature observations and IMU acceleration and angular velocity measurements in a single sliding-window nonlinear optimization. The cost function puts camera reprojection errors and IMU preintegration residuals into one equation and solves for the full state by minimizing their sum:

$$\min_{\mathcal{X}} \left\{ \sum_{(i,j) \in \mathcal{B}} \| \mathbf{r}_{\text{IMU}}(\mathbf{x}_i, \mathbf{x}_j) \|^2_{\mathbf{P}_{ij}} + \sum_{(i,l) \in \mathcal{C}} \| \mathbf{r}_{\text{cam}}(\mathbf{x}_i, \mathbf{f}_l) \|^2_{\mathbf{\Sigma}_l} \right\}$$

where $\mathbf{r}_{\text{IMU}}$ is the IMU preintegration residual, $\mathbf{r}_{\text{cam}}$ is the visual reprojection residual, and $\mathcal{X}$ collects the full state (poses, velocities, IMU biases, and 3D landmarks).

**Representative example: [FAST-LIO2 (Xu et al., 2022)](https://arxiv.org/abs/2107.06829)**

Without separately extracting edge or planar features, raw LiDAR points and IMU measurements are registered directly inside a single iterated error-state Kalman filter.

**Representative example: [LIO-SAM (Shan et al., 2020)](https://arxiv.org/abs/2007.00258)**

LiDAR feature points, IMU preintegration factors, and GNSS position measurements are jointly optimized in a single factor graph.

**Advantages:**
- **Information preservation**: retaining raw residuals and individual measurement covariances avoids premature compression loss, though final accuracy still hinges on modeling fidelity, linearization points, and outlier rejection.
- **Cross-state calibration**: when extrinsics, time offsets, or sensor biases are augmented into the state under sufficient motion excitation, visual or LiDAR residuals directly help refine IMU biases and calibration parameters.
- **Graceful degradation potential**: even when one sensor's measurements degrade, other sensors can continue estimation as long as they sufficiently constrain that state, provided that failure detection and observability analysis are in place.

**Disadvantages:**
- **Implementation complexity**: every sensor's observation and noise model must live inside one codebase, complicating design and debugging.
- **Computational load**: larger state vectors and dense raw measurement sets increase runtime demands.
- **Rigid coupling**: adding, removing, or swapping a sensor typically requires modifying the core estimator.

### Ultra-tightly Coupled

Ultra-tightly coupled fusion pushes integration one step further down to the internal signal-processing level of a sensor, a term used primarily in GNSS/INS navigation.

**Representative example: GNSS/INS ultra-tight integration**

Whereas tightly coupled GNSS/INS feeds pseudoranges computed by the GNSS receiver into a navigation filter, ultra-tight integration feeds the INS's predicted platform velocity back into the receiver's internal code and carrier tracking loops. Because the INS informs the receiver of vehicle or platform motion in advance, the tracking loops do not need to track large Doppler shifts directly and can narrow their bandwidth substantially. A narrower bandwidth admits less noise, preserving satellite lock even under heavy interference or weak signals.

**Analogous concepts in vision:**

In visual-inertial systems, the closest parallel is using IMU predictions to restrict feature-matching search windows or to compensate motion blur directly at the image level. By contrast, VINS-Mono does not fall into this category: its frontend tracks keypoints with standard KLT optical flow, while IMU measurements enter through preintegration in the backend and initialization.

### Comparison of Coupling Levels

The following table contrasts the trade-offs across all three coupling architectures.

| Property | Loosely Coupled | Tightly Coupled | Ultra-tightly Coupled |
|------|----------------|-----------------|----------------------|
| Fusion level | Output | Measurement | Signal |
| Information utilization | Low | High | Highest |
| Implementation complexity | Low | Medium–High | Very high |
| Modularity | High | Low | Very low |
| Partial failure handling | Easy | Requires design | Difficult |
| Representative systems | Independent VO + LO → EKF | VINS-Mono, LIO-SAM, FAST-LIO2, ORB-SLAM3 | GNSS/INS deep integration |

Most widely used open-source VIO and LIO pipelines, such as VINS-Mono, FAST-LIO2 and LIO-SAM, adopt a tightly coupled design. Ultra-tight coupling requires direct access to internal sensor signals and tracking loops, limiting its range of application. More recently, [FAST-LIVO2 (Zheng et al., 2025)](https://arxiv.org/abs/2408.14035) unifies LiDAR, IMU, and camera measurements inside a single estimator, reporting gains in accuracy and throughput under its benchmark evaluation protocol.

These coupling architectures all rest on probabilistic estimation and geometry. As learning-based methods entered the pipeline, the division of labor across stages began to shift.

---

## 1.4 What Deep Learning Changed and What It Did Not

For decades, sensor fusion relied on probabilistic estimation such as Kalman filters and factor graphs paired with geometric methods such as epipolar geometry and ICP. As deep learning reshaped computer vision in the mid-2010s, learning-based approaches rapidly entered sensor fusion as well, yet not every stage of the pipeline was replaced to the same degree.

### What Deep Learning Changed

**Feature extraction and matching.** Classical pipelines relied on handcrafted descriptors such as SIFT and ORB. [SuperPoint (DeTone et al., 2018)](https://arxiv.org/abs/1712.07629) learns keypoint detection and description jointly in a single network via self-supervision, maintaining stable keypoints across large changes in lighting and viewpoint. Building on learned keypoints, [SuperGlue (Sarlin et al., 2020)](https://arxiv.org/abs/1911.11763) uses graph neural networks (GNNs) and attention to match keypoints between two images with fewer mismatches than nearest-neighbor search. Detector-free matchers such as [LoFTR (Sun et al., 2021)](https://arxiv.org/abs/2104.00680) and [RoMa (Edstedt et al., 2024)](https://arxiv.org/abs/2305.15404) dispense with explicit keypoint detection altogether, establishing dense correspondences even across low-texture walls and floors.

Even with high scores on public benchmarks, deployment on a real vehicle or robot still requires measuring inference latency, memory footprint, and behavior under domain shift on embedded hardware.

**Place recognition.** [NetVLAD (Arandjelović et al., 2016)](https://arxiv.org/abs/1511.07247) aggregates CNN features through a learnable VLAD layer into a place descriptor, achieving higher recall than prior image-retrieval methods on the paper's benchmarks. Subsequently, [AnyLoc (Keetha et al., RA-L 2024)](https://arxiv.org/abs/2308.00688) combines DINOv2 features with unsupervised VLAD without additional retraining, validating performance across diverse environments including indoor, aerial, and underwater scenes. Because these neural retrieval methods differ substantially from classical DBoW2 in both feature representation and computational cost, fair comparison requires testing them side by side on the same dataset under an identical verification protocol.

**Monocular depth estimation.** Although single-view projective geometry cannot resolve absolute scale, [Depth Anything (Yang et al., 2024)](https://arxiv.org/abs/2401.10891) broadened the generality of monocular relative depth estimation by training on massive unlabeled datasets. Its successor, [Depth Anything V2 (Yang et al., 2024)](https://arxiv.org/abs/2406.09414), trains a teacher model on synthetic images and generates large-scale pseudo-labels on real images to obtain finer depth maps. Meanwhile, [Metric3D v2 (Hu et al., 2024)](https://arxiv.org/abs/2404.15506) targets zero-shot metric depth prediction on unseen cameras.

Even so, before feeding learned depth into sensor fusion, scale bias and prediction uncertainty must be verified on the target camera and operating environment.

**Map representations.** Ways of representing 3D scenes have also changed. NeRF compresses an entire space into the weights of a single neural network, whereas 3D Gaussian Splatting models a scene as a collection of 3D Gaussian ellipsoids whose positions and shapes are optimized. As a result, maps built by NeRF-SLAM or Gaussian Splatting SLAM can be photorealistically re-rendered from arbitrary viewpoints, unlike traditional point maps or voxel grids.

**Event cameras.** Apart from deep learning, sensor hardware itself is also changing. Event cameras, also known as neuromorphic vision sensors, do not capture full frames at fixed intervals. Instead, each pixel asynchronously records brightness changes as they occur, achieving microsecond temporal resolution and a wide dynamic range. In the [event camera survey (Chakravarthi et al., 2025)](https://arxiv.org/abs/2408.13627), the main applications likewise center on event-based VO and SLAM for high-speed motion and low-light environments, as well as fusion with conventional frame cameras.

### What Deep Learning Did Not Change

**State estimation backends.** Even as recognition and feature extraction move toward deep learning, the backend of practical systems such as VINS-Mono, LIO-SAM, and FAST-LIO2 continues to rely on Kalman filters and factor graph optimization for four reasons:

1. **Explicit uncertainty propagation**: Kalman filters and factor graphs directly propagate and compute state uncertainty from explicit observation models and covariance matrices. If the model is inaccurate or linearization and correlations are mishandled, that covariance also loses reliability, and observations from learned modules require separate uncertainty calibration when fed into the estimator.
2. **Physical models and constraints**: rigid-body kinematics and inertial dynamics can be written directly into state transitions and residual factors, and hard physical constraints can be enforced explicitly through optimization or parameterization so only physically valid solutions remain.
3. **Training data vs. calibration**: model-based estimators operate without large-scale supervised datasets. Sensor calibration, noise-parameter tuning, and validation data are still required, without the added burden of curating training distributions and label quality.
4. **Generalization**: learned odometry often degrades sharply when entering environments unseen during training (domain shift). Geometric methods are also affected by texture, lighting, dynamic objects, and sensor noise, yet they do not require retraining a model for every new environment.

**LiDAR odometry.** Since [LOAM (Zhang & Singh, 2014)](https://frc.ri.cmu.edu/~zhangji/publications/RSS_2014.pdf), geometric point-cloud registration (including ICP, GICP, and NDT) has remained the mainstream for LiDAR odometry. The geometric configurations under which these methods degenerate and fail (such as long corridors or open plains) are well characterized, and they deploy across environments without retraining. While learned LiDAR odometry shows competitive scores on specific benchmarks, whether it maintains accuracy across new sensor models and driving environments requires separate validation.

**Calibration.** The planar-checkerboard formulation of [Zhang (2000)](https://doi.org/10.1109/34.888718) remains the standard for camera intrinsic calibration, and OpenCV's `calibrateCamera` is implemented on this basis. Targetless calibration and deep-learning parameter estimation are also active research areas, yet their actual precision can only be assessed by comparing them side by side against target-based methods under the same sensor setup and collection conditions.

### Hybrid Approach

In recent practice and research, a hybrid architecture has gained wide adoption, borrowing the expressive power of deep learning at the frontend while retaining the rigor of classical probabilistic and geometric estimators at the backend.

```
[Learning-based frontend]         [Classical backend]
 SuperPoint/SuperGlue          Factor Graph / EKF
 Mono Depth Estimation    →    Nonlinear Optimization
 Semantic Segmentation         Kalman Filtering
 Place Recognition              Pose Graph SLAM
```

In this architecture, neural networks extract features, relative depth, or semantic labels from raw sensor data, while geometric and probabilistic estimators receive those outputs to estimate physically and geometrically consistent states over time. A representative example is [DROID-SLAM (Teed & Deng, 2021)](https://arxiv.org/abs/2108.10869), which finds features and dense correspondences with a learned network and then solves directly for camera poses and depth in a differentiable bundle adjustment layer.

### Classical and Learning-Based Methods by Area

The table below summarizes how classical and learning-based methods currently stand across core areas.

| Area | Classical | Learning-based | Practice |
|------|-----------|---------------|----------|
| Feature matching | SIFT/ORB + BF/FLANN | SuperPoint+SuperGlue → LoFTR → RoMa | Hybrid |
| Visual odometry | Feature-based (ORB) / Direct (DSO) | DROID-SLAM, DPV-SLAM | Choice depends on accuracy, compute, and domain |
| LiDAR odometry | ICP/LOAM | DeepLO-family | Geometry-centered, with learned components |
| Place recognition | BoW/VLAD | NetVLAD → AnyLoc | Mixed candidate retrieval, geometric verification |
| Depth estimation | Stereo matching | Mono depth (Depth Anything) | Separate roles for metric stereo and learned priors |
| Calibration | Target-based | Targetless + learning | Choice of target or targetless by requirements |
| Map representation | Occupancy/TSDF | NeRF / 3DGS | Coexistence |
| State estimation backend | KF / Factor Graph | End-to-end attempts | Model-based estimator with learned observations |

Across these areas, a clear division of roles has taken hold: learning-based models extract cues in the perception frontend, while model-based estimators integrate geometric constraints and uncertainty over time in the backend.

---

## 1.5 Scope and Organization

### Relation to robotics-practice

While robotics-practice covers the introductory background of Spatial AI broadly, this guide goes deep into sensor fusion, localization, and retrieval down to equations and implementation.

- Extending beyond overviews of the EKF and particle filter (PF), it develops derivations from the Kalman filter through the error-state Kalman filter (ESKF), IMU preintegration, and factor graph optimization (→ Chapter 4).
- Each sensor's noise model and observation equations are derived directly from physical principles and verified in code.

### Target Audience

This guide is written for robotics beginners and practicing engineers with working familiarity in the following fundamentals:

- **Linear algebra**: matrix operations, eigendecomposition, and singular value decomposition (SVD)
- **Probability**: probability distributions, conditional probability, Bayes' theorem, and Gaussian distributions
- **Basic optimization**: least squares and gradient descent
- **Python**: reading and running code built on NumPy and SciPy

---

## Summary

Because every single sensor carries limits rooted in its physical principle, sensor fusion requires choosing the right fusion type (complementary, competitive, or cooperative) and coupling level for the problem. Modern pipelines largely combine a learning-based perception frontend with a model-based estimation backend.

Sensor fusion begins by modeling each sensor's measurements mathematically for the estimator. Formulating how major sensors, including cameras, LiDAR, IMU, GNSS, and Radar, convert the physical world into observation equations and measurement errors establishes concrete measurement models (→ Chapter 2).
