# skeg: control and estimation in Rust

Two libraries that belong together:

- **[`skeg`](crates/skeg)** runs on small chips: PID, LQR, LQG, Kalman filters, digital filters. No
  `std`, no heap, on `nalgebra` with fixed sizes.
- **`skeg-lab`** runs on a computer and has no limits: everything below, on `faer`. It designs what
  `skeg` runs (`skeg_lab::chip` hands it over), and checks that `skeg` computes the right thing.

If it reacts to a measurement in real time, it belongs into `skeg`. If it needs a data set, it belongs
into `skeg-lab`. If it is about one kind of sensor or machine, it belongs into neither: `skeg` has the math, and models
of real things are up to who uses it. How data gets from a sensor to a controller is up to a middleware, such as
[Surf](https://github.com/ChanceCuddeback/Surf).

The rest of this page is about `skeg-lab`.

# skeg-lab: Data-Driven Science & Engineering

Working through Brunton & Kutz, *Data-Driven Science and Engineering*, as a
reusable Rust library plus one example package per chapter. The reinforcement-learning
part also follows Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.),
Chapters 1 to 14, in the example packages named `sbNN-*`. Nonlinear optimal control
follows Russ Tedrake's lecture notes [*Underactuated Robotics*](https://underactuated.mit.edu),
in `skeg-lab-optimal` and the example packages named `ua-*`.

## Layout

```
crates/
  skeg/                 what runs on chips, see its own README
  skeg-lab/             umbrella crate: re-exports everything behind Cargo features
  skeg-lab-core/        Mat type (faer), errors, grids (linspace/logspace), image + .mat I/O,
                        expm/solve/inv/pinv/rank/cond, MATLAB backslash (basic solution from
                        column-pivoted QR), cubic splines, entry-wise helpers (max_abs,
                        min_max), mean/median, Gaussian blur and anti-aliased resize (skimage)
  skeg-lab-decomp/      Ch 1: SVD + truncation, optimal hard threshold, randomized SVD, PCA;
                        an SVD through unblocked Householder QR for very long matrices, which keeps
                        singular values faer's SVD loses below ~1e-12 σ₁ (used by HAVOK)
  skeg-lab-spectral/    Ch 2: Fourier series, 1-D/2-D FFT, PSD filtering, spectral derivatives,
                        spectral PDE solvers (heat, advection, Burgers), spectrogram, Haar wavelets;
                        DCT-II/III and DCT basis matrices (Ch 3); linear/nonlinear Schrödinger
                        solver (harmonic oscillator, NLS) with integrating-factor RK4 (Ch 11)
  skeg-lab-sparse/      Ch 3: basis pursuit (interior point) and denoising (LASSO homotopy) with
                        certified exact solutions, CoSaMP/OMP, LASSO + k-fold CV + debiasing,
                        L1 (robust) regression, sparse representation classification, robust PCA,
                        QR-pivoted sparse sensor placement; Ch 4: elastic net (scikit-learn's
                        objective, optional MATLAB-style standardization), square-root LASSO
  skeg-lab-regression/  Ch 4: Nelder–Mead (SciPy `fmin`), Brent, steepest/alternating descent,
                        L-BFGS; polynomial libraries, E∞/E₁/E₂ line fits; ridge, Huber;
                        k-fold splits; KL divergence, AIC/BIC, AR(p) fits
  skeg-lab-classify/    Ch 5: k-means (Lloyd, k-means++), hierarchical clustering (7 linkages,
                        dendrogram coordinates, flat clusters), GMM by EM, LDA/QDA, linear and
                        kernel SVM (libsvm SMO), CART trees, random forests, stratified k-fold
  skeg-lab-dynamics/    RK4 integration, numeric linearization; Lorenz, pendulum, cart-pendulum,
                        the logistic map and the slow-manifold system of Sec. 7.4
  skeg-lab-control/     Ch 8: StateSpace, ctrb/obsv, CARE, LQR, LQE (Kalman), place,
                        Lyapunov/Gramians, c2d (ZOH), lsim/step/impulse; TransferFunction
                        (arithmetic, feedback, ss2tf/tf2ss), Bode, margins, H∞ norm;
                        Ch 9: discrete models + dlyap, Hankel singular values, balanced
                        truncation, balanced POD; Butterworth filters and sample-by-sample
                        IIR / discretized transfer functions (Ch 10)
  skeg-lab-sysid/       Ch 7: exact DMD, SINDy (polynomial libraries, sequentially thresholded
                        least squares, simulable models), EDMD, HAVOK; Ch 9: Hankel matrices,
                        snapshot shift pairs, ERA, OKID
  skeg-lab-nn/          Ch 6: small neural-network library on faer alone: dense, 2-D convolution
                        and max-pooling layers; linear/step/logistic/tanh/ReLU/radbas/softmax
                        activations; MSE and cross-entropy; backpropagation with a finite-difference
                        gradient check; SGD (mini-batch, momentum) and Adam with Keras' update
                        rules; seeded init and shuffling, early stopping, mapminmax scaling
  skeg-lab-mlc/         Ch 10: binary-coded genetic algorithm, extremum-seeking control
  skeg-lab-interp/      Ch 12: gappy POD (optionally quadrature-weighted) with κ(M), greedy
                        sensor placement (min condition number, diagonal-dominance proxy),
                        maximal-variance candidates (mode extrema), DEIM and Q-DEIM indices and
                        the DEIM projector U (PᵀU)⁻¹ for real or complex bases
  skeg-lab-rom/         Ch 11 (1st ed.): POD of real or complex snapshots (energy/rank selection,
                        projection, quadrature-weighted POD), POD-Galerkin ROMs of
                        `u_t = L u + γ|u|²u` with the cubic term as an offline tensor,
                        Gauss–Hermite functions, center-of-mass alignment of translating data
  skeg-lab-rl/          Ch 11 (2nd ed.) and Sutton & Barto: MDPs and dynamic programming, bandits,
                        Monte Carlo, TD and n-step methods, Dyna, MCTS, linear function
                        approximation, off-policy gradient and emphatic TD, eligibility traces,
                        actor-critic, models of conditioning; HJB on a grid. The crate docs map
                        chapters to modules
  skeg-body/            How robots with joints move, for chips: arms, and robots with a free base
                        of any tree of hinges and sliders, and a controller that follows a path with the model
  skeg-ur/              What is special about the arms of Universal Robots: a UR5e, and a wrapper for its torques
  skeg-lab-optimal/     Underactuated Robotics: plans, proofs and simulations for nonlinear
                        systems, on `nalgebra` like `skeg`. Dynamic programming, LQR and tracking,
                        regions of attraction by sums of squares, trajectory optimization,
                        LQR-trees, robust and stochastic control, identification, walking. What
                        runs in the loop is in `skeg`. The crate docs map topics to modules
  skeg-lab-plot/        Figure grids of line plots (linear/log axes, bars), 3-D line/point plots, box plots
                        (matplotlib's quartiles, whiskers and fliers) and matrix images
                        (incl. listed colormaps such as the book's CC2), animated GIFs (plotters)
examples/
  common/         paths (data/, output/) and timing helpers for the examples
  ch01-svd/       svd_image_compression, rsvd_comparison, optimal_threshold
  ch02-fourier/   inner_product, fourier_series, gibbs, gibbs_movie (GIF), dft_matrix,
                  fft_denoise, spectral_derivative,
                  fft_heat, fft_wave, fft_burgers, spectrogram_chirp, spectrogram_beethoven,
                  wavelets, fft2_image, fft_compress, fft_image_denoise,
                  wavelet_decomposition, wavelet_compress
  ch03-sparsity/  jelly_compress, underdetermined, audio_cs, measurement_matrices,
                  robust_regression, lasso_cv, sparse_classification, rpca_faces,
                  sensor_placement
  ch04-regression/ line_fits, gradient_descent (4.1–4.2); over_under_determined (4.3);
                  compare_regression (4.4); cross_validate (4.5); kfold_validation (4.6);
                  kl_divergence, aic_bic (4.7)
  ch05-classify/  iris_features, dogcat_features (5.1); supervised_unsupervised (5.2);
                  kmeans (5.3); dendrogram (5.4); gmm (5.5); lda (5.6); svm (5.7);
                  trees (5.8)
  ch06-nn/        dog_cat_linear (6.1); activations, dog_cat_patternnet (6.2); backprop (6.3);
                  sgd_surface (6.4); letters_cnn (6.5); lorenz_nn (6.6)
  ch07-dynamics/  lorenz, logistic_map (7.1); dmd_cylinder (7.2); sindy_lorenz (7.3);
                  koopman_slow_manifold (7.4); havok_lorenz (7.5)
  ch08-control/   lqr_cart_pendulum, lqr_vs_pole_placement, kalman_cart_pendulum,
                  lqg_cart_pendulum, sensor_selection (8.7); cruise_control (8.1);
                  bode_spring_mass, sensitivity, plant_inversion, rhp_zero_root_locus,
                  lqg_robustness (8.8)
  ch08-cartpole-app/  interactive egui app: tune LQR/LQG, noise, sensors, plant mismatch live
  ch08-pole-zero-app/  interactive egui app: drag poles and zeros; step, root locus, Bode and
                  margins update live; presets and challenges (8.1, 8.8)
  ch09-balanced/  gramian_ellipses, balanced_truncation, era_okid, okid_impulse
  ch10-data-driven-control/  ga_pid (10.2); esc_static, esc_rhp_zero (10.3)
  ch11-rom/       fourier_gaussian (11.1); harmonic_oscillator (11.2); soliton_rom (11.3);
                  translation, spiral (11.5). 1st-edition Ch 11; `ch11-rl` is the 2nd
                  edition's reinforcement-learning chapter
  ch12-interp/    gappy_reconstruction (12.1); gappy_convergence (12.2);
                  condition_placement (12.3); variance_placement (12.4);
                  deim_harmonic (12.5); deim_nls (12.6, with Q-DEIM)
  sbNN-*          Sutton & Barto, one package per chapter:
    sb01-tic-tac-toe/  learning_curve, exploratory_updates
    sb02-bandits/      testbed, epsilon_greedy, optimistic, ucb, gradient, parameter_study,
                       nonstationary, nonstationary_parameter_study, contextual
    sb03-mdp/          recycling_robot, gridworld_values
    sb04-dp/           iterative_policy_evaluation, jacks_car_rental, gamblers_problem
    sb05-monte-carlo/  blackjack_values, blackjack_optimal, off_policy_estimation,
                       infinite_variance, racetrack
    sb06-td/           random_walk, batch_updating, windy_gridworld, expected_sarsa_cliff,
                       maximization_bias
    sb07-n-step/       q_sigma, control_variates
    sb08-planning/     dyna_maze, changing_mazes, prioritized_sweeping, expected_vs_sample,
                       trajectory_sampling, rtdp, mcts
    sb09-prediction/   state_aggregation, td_state_aggregation, fourier_vs_polynomial,
                       coarse_coding, tile_coding, lstd
    sb10-control/      mountain_car, mountain_car_n_step, access_control
    sb11-off-policy/   baird, baird_tdc, baird_emphatic, tsitsiklis_van_roy,
                       value_error_geometry, a_split
    sb12-traces/       true_online_random_walk, mountain_car_lambda, sarsa_lambda_comparison,
                       off_policy_traces
    sb13-policy-gradient/  actor_critic_corridor, actor_critic_mountain_car, gaussian_lqr,
                       continuing_actor_critic
    sb14-conditioning/ blocking, second_order, temporal_primacy, isi, cr_timing
                  Cliff walking (Fig. 6.4), n-step TD (7.2), the λ-return and TD(λ)
                  (12.3, 12.6) and REINFORCE (13.1, 13.2) are in `ch11-rl`
  ua-*            Underactuated Robotics, one package per topic:
    ua-lqr/            double_integrator, balance, discrete_vs_continuous, manifold_lqr,
                       trajectory_stabilization
    ua-mpc/            linear_mpc, explicit_mpc, minimum_time, recursive_feasibility,
                       linear_mpc_timing, ilqr_swing_up, ilqr_realtime
    ua-dp/             double_integrator_mesh, mesh_refinement, pendulum_swing_up,
                       neural_value_iteration, policy_on_chip
    ua-swing-up/       pendulum_energy_shaping, cart_pole_swing_up, acrobot_swing_up, short_rail
    ua-lyapunov/       cubic_region, van_der_pol_region, lqr_region, pendulum_global,
                       common_lyapunov
    ua-trajopt/        double_integrator_plans, pendulum_dircol, cart_pole_dircol, acrobot_dircol,
                       shooting_vs_collocation, perching, quadrotor_flatness
    ua-feedback-planning/  rrt, funnel, lqr_trees, switching_on_chip
    ua-policy-search/  lqr_landscape, gradient_methods, signal_to_noise, sampling_swing_up,
                       tune_online
    ua-robust/         hinf_vs_lqr, tube_mpc, quadrotor_in_wind, acrobot_with_encoders,
                       metastable, identify_cart_pole, adaptive_pendulum, iterative_learning
    ua-arm/            follow_path, keep_distance, in_space (a UR5e with `skeg-body`)
    ua-legs/           rimless_wheel, compass_gait, slip, van_der_pol_orbit, zmp_walking,
                       four_legs, trot, alone, humanoid (robots that stand and walk in MuJoCo, with `skeg-body`)
reference/
  databook_python/  git submodule: the book's Python notebooks and DATA/
docs/             SKEG.md: why there are two libraries. MULTIBODY.md: the plan for robots with many joints
tools/on-chip/    Counts the clock cycles of the real-time controllers on a Cortex-M4F, in an emulator
py/               Python scripts that export reference arrays (.npy) for comparison tests
pixi.toml         Python environment for the notebooks and reference scripts
data/             extra datasets of your own (not committed)
output/           generated figures and reference arrays (not committed)
```

Dependency direction: `skeg-lab-core` ← `skeg-lab-decomp` ← `skeg-lab-sparse`, `skeg-lab-decomp`,
`skeg-lab-dynamics` and `skeg-lab-control` ← `skeg-lab-sysid`, `skeg-lab-core` ← `skeg-lab-control` ← `skeg-lab-mlc`, and `skeg-lab-core` ←
`skeg-lab-dynamics` ← `skeg-lab-spectral` (the spectral PDEs implement `Dynamics`) ← `skeg-lab-rom`; `skeg-lab-optimal` depends on `skeg`, `skeg-lab-control` and `skeg-lab-nn`; everything
else depends only on `skeg-lab-core`. `skeg-lab` depends on all of them but `skeg-lab-rl` and
`skeg-lab-optimal`, which you add on their own.

## Setup

```sh
git clone <this repo>
git submodule update --init --checkout         # the book's notebooks and data (optional)
pixi install                                   # Python env for notebooks (optional)
```

## Running

```sh
cargo test --workspace
cargo run -p ch01-svd --bin svd_image_compression   # -> output/ch01/*.png
cargo run -p ch01-svd --bin rsvd_comparison
cargo run -p ch01-svd --bin optimal_threshold
cargo run -p ch02-fourier --bin fft_burgers         # -> output/ch02/*.png (one binary per figure)
cargo run -p ch02-fourier --bin wavelet_compress
cargo run -p ch03-sparsity --bin audio_cs           # -> output/ch03/*.png
cargo run --release -p ch03-sparsity --bin rpca_faces   # ~1 min: 530 SVDs of 32256 × 64
cargo run -p ch04-regression --bin line_fits         # -> output/ch04/*.png
cargo run -p ch04-regression --bin aic_bic -- --trials 1000
cargo run --release -p ch04-regression --bin compare_regression   # ~80 s: 600 fits of a degree-19 library
cargo run --release -p ch04-regression --bin kfold_validation -- --sklearn   # the notebook's LASSO
cargo run -p ch05-classify --bin kmeans              # -> output/ch05/*.png
cargo run -p ch05-classify --bin dendrogram -- 3     # optional seed for the random data
cargo run --release -p ch05-classify --bin trees     # incl. the census tree and a 500-tree forest
cargo run -p ch06-nn --bin dog_cat_linear           # Figs 6.3–6.4 -> output/ch06/*.png
cargo run --release -p ch06-nn --bin letters_cnn    # ~30 s: CNN on the letters A/B/C (Codes 6.4–6.6)
cargo run --release -p ch06-nn --bin lorenz_nn      # ~1 min: NN flow map of Lorenz (Figs 6.14–6.17)
cargo run --release -p ch07-dynamics --bin dmd_cylinder   # -> output/ch07/*.png (needs DATA/VORTALL.mat)
cargo run --release -p ch07-dynamics --bin sindy_lorenz
cargo run --release -p ch07-dynamics --bin havok_lorenz   # ~45 s: SVD of a 100 × 49 900 Hankel matrix
cargo run -p ch08-control --bin lqr_cart_pendulum     # -> output/ch08/*.png
cargo run -p ch08-control --bin lqr_cart_pendulum -- --exact
cargo run -p ch08-control --bin lqg_cart_pendulum -- --no-disturbance
cargo run -p ch08-control --bin bode_spring_mass      # Figs 8.23–8.25, ss2tf/tf2ss
cargo run -p ch08-control --bin lqg_robustness        # Doyle 1978: LQR vs LQG margins
cargo run -p ch08-cartpole-app --release          # interactive cart-pendulum (egui)
cargo run -p ch08-pole-zero-app --release         # pole-zero playground (egui)
cargo run -p ch09-balanced --bin balanced_truncation  # Figs 9.3–9.4 -> output/ch09/*.png
cargo run -p ch09-balanced --bin era_okid             # Figs 9.6–9.7
cargo run -p ch10-data-driven-control --bin ga_pid       # Figs 10.11–10.15 -> output/ch10/*.png
cargo run -p ch10-data-driven-control --bin esc_static   # Figs 10.18–10.19
cargo run -p ch10-data-driven-control --bin esc_rhp_zero # Fig 10.21
cargo run -p ch11-rom --bin harmonic_oscillator   # Figs 11.2–11.3 -> output/ch11/*.png
cargo run -p ch11-rom --bin soliton_rom           # Figs 11.4–11.5 + NLS POD-Galerkin ROMs
cargo run -p ch11-rom --bin spiral                # Figs 11.9–11.13
cargo run -p ch12-interp --bin condition_placement    # Figs 12.8–12.11 -> output/ch12/*.png
cargo run -p ch12-interp --bin deim_nls               # Fig 12.16: NLS POD–DEIM ROM, Q-DEIM
cargo run --release -p sb04-dp --bin jacks_car_rental      # Sutton & Barto Fig 4.2 -> output/sb04/*.png
cargo run --release -p sb10-control --bin mountain_car     # Figs 10.1–10.2
cargo run --release -p sb11-off-policy --bin baird         # Fig 11.2: off-policy divergence
cargo run --release -p ua-mpc --bin ilqr_realtime          # ~40 s: a pole planned anew every 25 ms -> output/ua-mpc/*.png
cargo run --release -p ua-feedback-planning --bin lqr_trees
cargo run --release -p ua-lyapunov --bin van_der_pol_region
```

Examples read the book's data from the submodule (`skeg_lab_examples::data_path`).
Without it, the Chapter 1 image examples fall back to a synthetic image.

### Errata found along the way

- **Eq. 8.68 (cart-pendulum linearization)** has a sign error for the pendulum-up
  case: `∂v̇/∂θ` is `−mg/M` at both fixed points, not `b·mg/M`. This is verified by
  numerical linearization (`skeg_lab_dynamics::linearize`). `CartPendulum::book_linear_model`
  reproduces the book; `CartPendulum::linear_model` is the exact Jacobian. The Ch 8
  examples use the book's model by default (pass `--exact` to switch). The exception
  is `lqg_cart_pendulum`: LQG designed on the book's model is unstable on the real
  plant (closed-loop eigenvalue ≈ +4.0), so it uses the exact model unless `--book`.
- **OKID in the Python notebook (`CH09_SEC03_ERA_OKID`)** sums Eq. 9.55 only to
  `k − 1` (`for i in range(k-1)`), dropping one term per Markov parameter. On the
  book's test system it recovers the impulse response with about 48% error, and more
  data does not help; with the sum to `k` (as in the book's equation and MATLAB code)
  the error is 1%. `py/ch09_reference.py` prints both.
- **`control.balred` is continuous-time only** (python-control 0.10 hard-codes
  `dico = 'C'`). The Ch 9 notebook applies it to the discrete test system, which
  then keeps the 45 poles with Re z > 0 as "unstable" and returns an order-45 model
  instead of the order-10 balanced truncation of Fig. 9.4. `skeg-lab-control`'s `balred`
  is checked against SLICOT's AB09AD called with `dico = 'D'` instead.
- **Fig. 9.3** says the first 10 Hankel singular values hold 92.9% of the energy;
  for the system in `DATA/testSys_ABCD.mat` it is 92.2% (confirmed independently
  with SciPy), so the book's figure presumably came from a different `drss` draw.
- **Ch 2 notebooks**: the image low-pass filter (`CH02_SEC06_3`) centers its disk one
  frequency bin off zero, so its output is not exactly real; `lowpass_disk` centers it
  (the two differ by 0.2%). The wavelet compression notebook (`CH02_SEC06_5`) takes its
  threshold over the zero-padded `coeffs_to_array` output; `HaarCoeffs2::compress` uses
  the coefficients themselves (thresholds differ by < 0.1%).
- **Ch 3 notebooks** solve their L1 problems with SciPy's SLSQP, which stops far from
  the optimum (the book uses CVX). The sparse representation notebook also divides the
  least-squares coefficients by the downsampled library's column norms, although they
  multiply the full-resolution training faces; `sparse_classification` leaves that out.
  The audio notebook imports a `cosamp_fn` module that is not in the repository.
- **Ch 4 notebooks**: the gradient-descent notebook (`CH04_SEC02_1`) builds
  `RectBivariateSpline(x, y, F)` from a `meshgrid` array indexed `[y, x]`, so it
  descends the transposed surface using a gradient with its components swapped (see
  `gradient_descent.rs`). `CH04_SEC07_2_RegressAIC_BIC` does not run: it never imports
  `sm` and uses `statsmodels.tsa.arima_model`, removed in statsmodels 0.13.
  In Secs 4.3–4.6:
  - `CH04_SEC03_1` gives its non-smooth L1 objectives to SLSQP and BFGS, so its zeros
    are only small. For the matrix case it uses `np.linalg.norm(·, ord=2)` (spectral
    norm) and `ord=1` (largest column sum) where the text means the Frobenius and
    entry-wise norms.
  - `CH04_SEC04_1` and `CH04_SEC06_1` predict with `phi @ coef_`, dropping the fitted
    intercept of the penalized models.
  - Both `np.linalg.lstsq` cells stand in for MATLAB's backslash, but `lstsq` returns
    the minimum-norm (SVD) solution like `pinv`. Backslash returns the basic solution
    from column-pivoted QR (`skeg_lab_core::linalg::backslash`).
  - The model-order sweeps in `CH04_SEC04_1` and `CH04_SEC05_1` allocate `jj + 1`
    columns but fill only `jj`, so the first model is all zeros.
  - `CH04_SEC06_1` uses `Lasso(alpha=1)` on unstandardized columns. MATLAB's `lasso`
    standardizes by default, and only the standardized fit finds the book's quadratic
    model. Its "Thresholded" panel plots the unthresholded loadings (`Atot`, not
    `Atot2`).
- **Ch 6 (neural networks)**:
  - Eqs. 6.16, 6.21 and 6.22 update the weights by `+δ ∂E/∂w`, which climbs the
    error; gradient descent subtracts (Eqs. 6.26 and 6.29 have the right sign).
    `backprop` runs the book's Fig. 6.10 example with the sign corrected.
  - Code 6.3 (SGD) draws new indices `ind1, ind2` each step but keeps interpolating on
    the first subgrid `i1, i2`, so it is gradient descent on one fixed 100-point
    interpolant. `CH06_SEC04_1` redraws `i1, i2` but keeps the old values `F[i1, i2]`,
    and passes row (y) indices as x-coordinates to `interp2d`. `sgd_surface` draws a
    new subgrid each step; `--fixed-batch` reproduces the printed code.
  - `CH06_SEC06_1_NNLorenz` cannot train: its last layer has 10 outputs for 3-D
    targets, it fits a regression with `categorical_crossentropy`, and its `logsig`
    and `radbas` activations go through `K.eval`, which cuts the gradient. It also has
    no prediction step (Code 6.9). `CH06_SEC01_1_NN` stops before Code 6.2
    ("To be implemented: Python version of Matlab's patternnet()").
  - Keras' `Adam` computes the bias correction `√(1 − β₂ᵗ) / (1 − β₁ᵗ)` with β₁, β₂
    rounded to float32, even for float64 models, so its first step is 6.7e-6 shorter
    (relative) than the formula. `skeg_lab_nn::Adam` uses the exact values.
- **Ch 7 notebooks**: `CH07_SEC04_Koopman` and `CH07_SEC05_HAVOK_Lorenz` stop before
  their figures: the Koopman notebook plots the analytic embedding but never fits it to
  data, and the HAVOK notebook ends after the regression (`koopman_slow_manifold` adds
  the EDMD fit; `havok_lorenz` the forcing, its statistics and the simulated model).
  The HAVOK notebook differentiates every interior sample, while Code 7.3's MATLAB loop
  stops one sample short; `havok` follows the notebook. With the setting Code 7.3
  recommends (`Δt = 0.001`, 100 delays, rank 15), the fit needs singular values down to
  `3·10⁻¹³ σ₁`. faer 0.24's QR and SVD drop Householder reflections that small and
  return `σ₁₅` four times too large, which makes the fitted model unstable on long
  records; `Svd::new_via_qr` keeps them and matches NumPy.
- **ESC through a right-half-plane zero (Sec. 10.3, Fig. 10.21)**: with the
  compensator `50 (s − 4)/(s − 0.01)` as printed, the loop climbs instead of
  descending and overflows by `t ≈ 55`; it needs a minus sign to seek the minimum
  of `J`, which the Simulink diagram must carry in an unlabeled block. The formula
  also writes the change in the objective as `0.05 δ(t − 10)`, while the Simulink
  block is a step ("Step in J"); `esc_rhp_zero` uses the step.
- **Code 10.1** is cut off in the PDF after the `lsim` line; the cost is the LQR
  cost stated in the text, `J = ∫ Q (1 − y)² + R u² dt` (rectangle rule).
- **Ch 12 (gappy POD, DEIM)**:
  - Code 12.5 (and `CH12_SEC03_1`, `CH12_SEC04_1`) loops over `n − jsense` candidate
    sensors (`n − jsense − 1` in Python) at step `jsense`, so the last free grid point
    is never tried. `skeg_lab_interp::greedy_placement` tries all of them.
  - The text for the condition-number proxy (Sec. 12.3) prints the wrong two lines of
    code (`nall=setdiff(nall,ns)` and `P=zeros(n,1); P(ns)=1;`). The change is
    `con = 2*sum(diag(M2)) - sum(M2(:))` with `argmax`, as in the notebook.
  - Until 10 sensors are placed for the 10-mode basis, `M` is singular and `κ(M)` is
    rounding noise, so the first nine condition-number choices depend on the
    floating-point details. The book's first four sensors are x23, x52, x37, x77;
    NumPy picks x59, x42, x28, x72 and `condition_placement` x23, x68, x76, x51.
    From the tenth sensor on, NumPy and Rust agree step for step (`κ` to 1e-14). The
    proxy reproduces the book's x37, x38, x36, x31 exactly.
  - `CH12_SEC02_1` and `CH12_SEC04_1` draw sensors with `np.random.choice(n, k)`,
    i.e. *with* replacement, where the book's `randsample(n, k)` draws without. The
    Sec. 12.2 notebook also appends `Cfull` instead of `log(Cfull)` to the
    condition-number bars, and `CH12_SEC04_1` uses all 55 extrema for bar (c) of
    Fig. 12.14 (the caption says a random 20) and sorts the 100 errors and condition
    numbers separately for bar (d). The notebooks call `np.math.factorial`, which
    NumPy 2.0 removed.
  - The DEIM notebooks project with `Psi.T` where MATLAB's `Psi'` is the conjugate
    transpose. That is wrong for complex POD modes; it works only because LAPACK
    returns nearly real modes for the NLS data (|Im Ψ| < 0.007).
  - Sec. 12.6 calls `ode45` a "4th-order Runge-Kutta routine"; it is the adaptive
    Dormand–Prince 4(5) pair. The rank-3 DEIM ROM reproduces `|u|` to 3% but drifts in
    phase: the error in `u` itself is 36% by `t = 2π` (in NumPy too).

- **Ch 11 notebooks (1st edition)**: `CH11_SEC02_1_HarmonicOscillator` writes the
  third Hermite polynomial as `4x²` instead of `4x² − 2`, so its "Gauss–Hermite mode 3"
  is not an eigenfunction (overlap 0.58 with the ground state instead of 0;
  `py/ch11_rom_reference.py` prints it). It also samples `np.arange(0, 20, .2)`,
  100 snapshots, where the book has 101 (`0:0.2:20`). `CH11_SEC01_1_Fig11p1` keeps
  wavenumbers `−(j+1) … j` (one more negative than positive, so the reconstruction is
  complex) and labels `2j` kept modes as `2(j+1)+1`; its first point, labeled "3
  modes", has no modes at all (the error equals `‖u‖`). `fourier_gaussian` truncates
  symmetrically.
- **Eq. 11.70 (Simpson-weighted POD)** multiplies the snapshots by the weights
  `1 4 2 4 … 4 1`. That makes `X W² X*`, not the quadrature `X W X*` of the
  correlation `R` (Eq. 11.57); `Pod::weighted` uses `√w`. On the `N = 2` soliton the
  Simpson-weighted modes do not reduce the ROM error (25.5% vs 25.4% mean for `r = 2`).
- **Sec. 11.3**: the two-mode equations (Eqs. 11.43–11.44) treat the POD modes as real
  (`|ψ₁|²ψ₂²`, normalization by `⟨ψ_j, ψ_j⟩`); POD modes of the complex NLS data are
  complex. `GalerkinRom` projects with `Ψ*`, which reduces to the book's equations
  for real orthonormal modes. Even so, the `r = 2` ROM drifts in phase as the book
  says: 44% relative error at `t = 2π` (`r = 4`: 3.5%).
- **Ch 5 (1st edition)**:
  - Code 5.12 (and the notebook) cross-validates LDA with the cats offset by 60
    instead of 80, so the "cats" include 20 dogs, and its error formula counts each
    error twice. With both slips it reports 45.1%. Fixing the offset alone gives 29.7%,
    and fixing the count alone gives 22.5%. With both fixed the mean error is 14.8%
    (`lda` prints all four).
  - The book's iris tree splits petal length at 2.35; CART midpoints give 2.45.
  - Fig. 5.1's caption says "the first three" features, but Code 5.1 plots columns
    1, 2 and 4.
  - The notebook's census bar chart assigns its labels to the wrong bars. It also
    averages the one-hot importances of each variable where they should be summed.
  - MATLAB's `fitcsvm(..., 'KernelFunction', 'rbf')` uses γ = 1; the notebook's
    `SVC(kernel='rbf', gamma='auto')` uses γ = 1/20. `svm` runs both.
  - The notebook displays the dog/cat images mirrored, and its histograms use
    `np.histogram` bins instead of MATLAB's `hist` centers. `dogcat_features` follows
    MATLAB in both.
  - SVD signs are arbitrary. LAPACK and faer pick different signs for 16 of the 21
    leading raw modes. `ch05_classify::orient_dogs_low` flips each mode so the dogs
    load lower than the cats, which reproduces the book's signs.
  - The two-component GMM has several local maxima. From a k-means++ start the Rust
    EM gets close to the book's fit (AIC −792.65 vs −792.81). scikit-learn started
    from the true split reaches 0.45/0.55 and AIC −789.7.

### Where the Sutton & Barto figures differ

The results are checked against exact solutions (linear solves, dynamic programming,
enumeration) wherever the problem allows it. Most figures use fewer runs than the book;
each binary prints how many. Setups that the book leaves open are our choices, and the
header of each binary names them. The main differences:

- **Eq. 7.17 with σ = 1** is not n-step SARSA update by update: its control variate adds
  a term that is zero only on average. `Backup::QSigma` has a switch for it.
- **Residual gradient (Examples 11.2 and 11.3)**: the naive version finds 3/4 and 1/4 on the
  A-split problem. With double sampling it finds the true values there, and fails only on
  the A-presplit problem.
- **Off-policy Monte Carlo control (Sec. 5.7)** can stay wrong forever when the greedy
  policy loops, because it learns only from the greedy tail of finished episodes. `racetrack`
  therefore uses on-policy control for its main result.
- **Dyna maze (Example 8.1)**: a random walk needs 869 steps on average to finish the first
  episode (exact), about half of what the book reports.
- **Racetrack**: the tracks resemble those of Fig. 5.5 but are not guaranteed to be the same.
- **Chapter 14**: the parameters are ours, and the docs cite sections, not figure numbers.

### What is not there from Underactuated Robotics

- Planning that needs integer programs (footsteps, graphs of convex sets), control of a whole
  humanoid, contact with several unknown contact points, and imitation learning.
- The solvers use the methods of those in Drake: a minimum degree order and dense fronts for sparse
  problems, an interior-point method with a filter as in IPOPT, and sums of squares that split by
  symmetry. On the problems in the tests they are about as fast as Clarabel and OSQP or faster. But they are far
  younger, run on one core, and have no second-order cones (`skeg::optimize` does) and no warm start. The semidefinite solver stores
  full matrices, so some 2500 constraints are its limit. The largest region of attraction in the tests
  has four states.
- Times per control step in the examples are from a desktop computer. `tools/on-chip` counts the clock cycles on a
  Cortex-M4F in an emulator. That includes neither waiting for flash memory nor interrupts, so measure on your own chip.

## Comparing against the Python reference

```sh
pixi run notebook                              # browse the reference notebooks in Jupyter
pixi run run-notebook reference/databook_python/CH01/CH01_SEC02.ipynb   # execute one -> output/notebooks/
pixi run test-ref                              # export .npy from py/*.py, then run ignored Rust tests
```

Tests that need the submodule or Python output are `#[ignore]`d, so plain
`cargo test` works with neither. Environments: `default` (numpy, scipy,
python-control, scikit-learn, ...), `extras` (librosa, tensorly) and `ml`
(TensorFlow/Keras from PyPI): `pixi run -e ml ...`.

`py/ch02_fourier_reference.py` re-runs every Ch 2 notebook computation with fixed
seeds. Results agree to rounding (~1e-15), except: the heat, wave and Burgers solutions,
where the notebooks' `odeint` tolerance limits agreement to 1e-7 to 1e-10; and FFT image
compression at 10%, where the coefficient at the threshold belongs to a conjugate pair
tied to within rounding, which rustfft and numpy break differently (one coefficient of
3 million). Haar wavelet compression matches PyWavelets bit for bit.

`py/ch03_sparsity_reference.py` solves the Ch 3 convex programs with cvxpy (Clarabel)
and polishes them on their support, checking a dual certificate, so the references are
exact; the Rust solvers return certified solutions, and everything agrees to rounding
(1e-13 or better): basis pursuit, basis pursuit denoising, LAD regression, CoSaMP (a NumPy
port selects the same support), LASSO cross-validation against scikit-learn, robust
PCA (same iteration count), the skimage face downsampling, and the QR sensor pivots.
`py/ch04_regression_reference.py` checks Ch 4 against SciPy, scikit-learn, cvxpy and
statsmodels. Nelder–Mead reproduces `fmin` step for step (same iterates, iteration and
evaluation counts); ridge, k-fold splits, histogram KL divergences and AR(p) fits agree
to ~1e-15; Huber agrees with `HuberRegressor` to 1e-6 (different optimizers, same
convex objective). The elastic net matches scikit-learn's `ElasticNet` to rounding. The
square-root LASSO agrees with cvxpy to 1e-5 and reaches a slightly lower objective.
On the degree-19 library of Sec. 4.4, `pinv` agrees with NumPy's to 1e-6; that
library's condition number limits the agreement.

`py/ch05_classify_reference.py` exports Ch 5 results from NumPy, SciPy and
scikit-learn. Given the same data and starting points, the deterministic algorithms
agree to rounding:
- k-means (Lloyd, as scikit-learn implements it) gives the same labels and iteration
  counts, with centers within 7e-16.
- All seven SciPy linkages give the same merge order, with heights within 3e-16.
- The dendrogram leaves, coordinates, colors and flat clusters are identical.
- The GMM fitted by EM agrees to 1e-15, iteration count included.
- The SVD features agree to 3e-13 up to sign.
- libsvm decision values agree to 1e-8 for the linear kernel and 7e-7 for RBF
  (libsvm's stopping rule). The support sets are the same.
- The CART trees have the same node sizes and impurities to 1e-14. Their thresholds
  agree to 3e-8, because scikit-learn rounds the data to float32.
- LDA and QDA agree to 1e-15 after rescaling the covariance normalization:
  scikit-learn uses 1/n, MATLAB and `skeg-lab-classify` use 1/(n − K).

Random forests can only agree statistically. Their 10-fold accuracies are 0.931
(skeg-lab) and 0.930 (scikit-learn). The census importances differ by up to 0.013.
`py/ch06_nn_reference.py` fixes everything random (weights, inputs, targets) for three
small networks: dense tanh/logistic/softmax with cross-entropy, dense ReLU/radbas/linear
with MSE, and conv–ReLU–max-pool–softmax. Forward passes, losses and backpropagated
gradients agree with a NumPy implementation and with Keras (float64, `GradientTape`) to
3e-16; three steps of SGD with momentum and of Adam agree with NumPy to 1e-14, one
SGD step with Keras to 1e-16 (one Adam step to 6.7e-6, see the errata). The Code 6.1
pseudo-inverse classifier agrees with NumPy to 4e-15 and the notebook's scikit-learn
`Lasso()` to 4e-4 (scikit-learn's loose default tolerance; same 51 nonzero pixels).
Training runs are compared only statistically: the letters CNN of Sec. 6.5 reaches
90.4–93.3% test accuracy here (3 seeds each with MATLAB's `sgdm` defaults or the
notebook's Keras defaults) against 88.4–92.3% for Keras (3 seeds,
`pixi run -e ml python py/ch06_nn_reference.py --train`) and "approximately 93%" in
the book. The Keras arrays need the `ml` environment; `export-ref` exports the NumPy
ones and the Keras test is skipped without them.

`py/ch07_dynamics_reference.py` reruns the Ch 7 notebooks and exports their Lorenz
trajectories, so the Rust fits see the same data. DMD of the cylinder wake agrees with
NumPy to 1e-14 in the eigenvalues and 4e-13 in the scaled modes `Φⱼ bⱼ`; SINDy
reproduces the notebook's `Ξ`, sparsity pattern included, to 4e-15; HAVOK (Code 7.3)
agrees to 2e-9, the precision of its smallest singular values.

`py/ch11_rom_reference.py` re-runs the Ch 11 notebooks with `odeint` at
rtol = atol = 1e-10 (and the book's 101 harmonic-oscillator snapshots), and adds a
NumPy POD-Galerkin ROM of the `N = 2` soliton. The Schrödinger solutions (integrating-factor
RK4 at Δt = 5e-4) agree to 1.5e-8 or better and their singular values to 1e-9; the
`r = 2` ROM prediction agrees to 2e-9; Fig. 11.1 errors, Gauss–Hermite functions and
the translation and spiral singular values agree to rounding (1e-11 or better).

`py/ch12_interp_reference.py` re-runs the Ch 12 notebooks with fixed masks. Given
NumPy's harmonic-oscillator modes, the gappy matrices, fits and condition numbers agree
to 1e-14, the greedy placements step for step once `M` has full rank, the proxy and
extrema selections exactly. The modes themselves agree to 1e-4 (both take 9th-order
FFT derivatives, which amplify rounding). The NLS snapshots agree with SciPy's DOP853
at rtol 1e-11 to 1e-7, and the DEIM ROM to 4e-8; the DEIM and Q-DEIM points match.

The scripts in `py/underactuated` compute the answers for `skeg-lab-optimal` and for the planners
in `skeg` with Drake 1.60, its solvers (SNOPT, IPOPT, Clarabel, CSDP, OSQP) and SciPy. The answers are small text files
in `tests/reference`, so these tests are not ignored and need no Python. To compute them again
and compare:

```sh
pip install drake==1.60.0 underactuated==2026.9.8 scipy
python py/underactuated/lqr_reference.py --check
```

`py/mujoco_reference.py` and `py/mujoco_legs.py` do the same for `skeg-body` with MuJoCo and Clarabel. They need `pip install mujoco clarabel scipy`, and the second one starts the controller, so
first `cargo build --release -p ua-legs`. So does `py/mujoco_sight.py`, which shows how well robots see the ground. `py/map_reference.py` only needs scipy. `py/g1_links.py` reads the description of the humanoid from a clone of
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).

The notebooks follow the 2019 first edition; section numbers may differ from
the second edition. They convert images with `np.mean(A, -1)`; use
`image_io::GrayMethod::Mean` to match.

## Using it from another project

```toml
[dependencies]
skeg-lab = { path = "../Skeg/crates/skeg-lab" }
# or pick modules:
skeg-lab = { path = "../Skeg/crates/skeg-lab", default-features = false, features = ["control", "dynamics"] }
# or depend on one crate directly:
skeg-lab-decomp = { path = "../Skeg/crates/skeg-lab-decomp" }
```

```rust
use skeg_lab::prelude::*;

let x = Mat::from_fn(100, 50, |i, j| ((i * j) as f64).sin());
let svd = Svd::new(x.as_ref())?;
let x10 = svd.reconstruct(10);
```

## Conventions

- `Mat` is `faer::Mat<f64>` (column-major). `skeg_lab::faer` re-exports the exact faer version.
- Snapshot/data matrices store **states as columns** (DMD, SINDy, POD), except `Pca`
  and `skeg-lab-classify`, which take **observations as rows** like the book's PCA and
  classification sections (and scikit-learn).
- Images load as grayscale matrices in `[0, 1]`, with pixel `(row, col)` at entry `(row, col)`.
- Library crates return `skeg_lab_core::Result`; examples use `anyhow`.
- `grid::arange` uses NumPy's fill rule, so grids match the notebooks bit for bit.
- Generic numerics used by more than one chapter (interpolation, statistics, matrix
  helpers) go in `skeg-lab-core`; `examples/common` is only for running the examples
  (paths, dataset loaders, timing).
- Dependencies are pinned to a minor version in the root `Cargo.toml`, because
  most of them are pre-1.0 and break on minor bumps.

## Adding a chapter

1. Put reusable algorithms in the matching `crates/skeg-lab-*` crate, with unit tests.
2. Create `examples/chNN-topic/` (copy `ch01-svd/Cargo.toml`), one binary per figure in `src/bin/`.
   Sutton & Barto chapters are named `sbNN-topic`, topics of Underactuated Robotics `ua-topic`.
3. Write figures to `skeg_lab_examples::output_path("chNN", "name.png")`.
4. Optional: add `py/chNN_*_reference.py` exporting `.npy` arrays, add it to the
   `export-ref` task in `pixi.toml`, and compare in an `#[ignore]` test.

## Workflow

Branches (`main` / `dev` / `feature/*`), CI and the lint policy are described in
[CONTRIBUTING.md](CONTRIBUTING.md). Run `pixi run ci` before pushing.
