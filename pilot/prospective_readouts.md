# Prospective motion readouts

[The master protocol](protocol.md) specifies display rates, integration steps, the four phases, carriers, windows, eligibility and forecasts. All seven readouts use the same presentations. Increasing retinal coordinate \(v\) is rightward in the stimulus convention. Keep the two mirror means and the signed difference before orientation.

## Measuring each presentation

Use the full released graph in checkpoint-native node order. Let \(a_i(t)\) denote membrane activity after an Euler update driven by the displayed image. When a frame contains two updates, compute the score from each post-update neural state and then average. Use the gray initialization and stimulus-specific adaptation in the master protocol. Score the post-update states in the specified window, including the first and last. Weight the samples uniformly. Temporal chunking must preserve recurrent state and one score per update.

The signed axial coordinates of central neurons satisfy \(\max(|u|,|v|,|u+v|)\leq5\). Each T4/T5 subtype contributes one neuron at each of the 91 positions. Use float64 means of emitted values. Let \(m_k(t)\) be the spatial mean of subtype \(k\) and \(r_k(t)\) the spatial mean of \(\max(0,a_i(t))\) over its individual cells. The opponent weights in the order T4b, T5b, T4a, T5a are \((+1/2,+1/2,-1/2,-1/2)\).

| Key | Per-update score before mirror subtraction | Raw units |
| --- | --- | --- |
| opponent | Weighted sum of \(m_k\) | Model membrane activity |
| T4b, T5b, T4a, T5a | The corresponding \(m_k\), prior to opponent weighting | Model membrane activity |
| rectified_opponent | Weighted sum of \(r_k\), after rectification at each cell and update | Rectified model activity |
| flow_x | Mean horizontal output from the trained flow decoder at the same 91 hexals | Released decoder output units |

Single-subtype scores retain their native signs. Each one has its own orientation control. Subtype weights enter only the two composite opponent scores.

## Learned horizontal flow

Use the decoder attached to the same official checkpoint as the network. In FlyVis 1.2.0, NetworkView.init_decoder returns a mapping keyed by task. Select the flow head, verify the presence of its checkpoint state dictionary and load all its parameters and buffers strictly. Missing weights, incompatible fields, an incompatible output shape or missing coordinates make this readout unavailable on that checkpoint. Record the reason. The package recovery utility can log a warning and leave an initialized head in place if the trained weights are missing.

Use evaluation and inference mode on CPU. Pass the **full neural state** after each update in the released graph's node order, with dimensions [batch, updates, nodes]. DecoderGAVP.forward selects the output populations and rectifies their individual potentials internally. Retain the released convolutions, padding, output normalization and trained batch-normalization statistics. Take channel zero of the dense [batch, updates, 2, hexals] result and average only the central 91 output positions. The head receives all its usual inputs, including cells outside those positions. Obtain signed output coordinates from flyvis.utils.hex_utils.get_hex_coords at the connectome extent. Check their order against the head's shifted u,v arrays. Applying the radius test to the shifted indices would displace the region.

In datasets/rendering/eye.py the retinal sampler places increasing \(v\) at increasing image \(x\). The package's datasets/sintel_utils.py reads flow component zero as image-horizontal displacement and divides it by image height. Its sign inversion affects only component one. The dataset builder preserves channel order during hexagonal sampling. Report flow_x in released decoder units and retain the native channel even if a particular checkpoint calibrates poorly.

## Oriented response

At each phase average the readout over the prescribed scored window on each mirror presentation. Store \(D_\phi=(\bar y_+-\bar y_-)/2\), with the rightward presentation first. Preserve the underlying mirror means, raw \(D_\phi\), calibration values and orientation sign. For the opponent readouts preserve their four constituent subtype means per direction. Negative membrane activities are valid unrectified observations.

Each model, wavelength, integration step, display and readout has an independent constant-mean-gain 2 Hz control. A finite nonzero common sign in **all four phases** supplies a provisional multiplier \(s\in\{-1,+1\}\). A zero, missing phase, nonfinite value or mixed signs yields an uncalibrated readout. Retain its native values and status. Apply the same \(s\) to every gain at that setting. Use the constant-mean tuning controls to define \(T(f)=s\,\mathrm{mean}_{\phi}D_\phi(f)\). The effect scale is the maximum positive \(T(f)\) on the 0.5-Hz grid from 0.5 through 12 Hz inclusive for that readout and setting. Select the lowest frequency among exact maximizers. Higher calibration knots support spectral interpolation only. Accept the provisional sign only when every oriented 2-Hz phase response divided by this peak is strictly above the registered zero band (±1e−6). A failed check makes the readout unavailable. The oriented opponent peak sets the common physical carriers for comparing readouts. Eligibility and strength thresholds use the relevant readout's own peak. Apply the four-phase control eligibility of the master protocol. All four oriented responses at or below \(-0.10\) times the matching peak meet its primary reversal threshold. Also report strict negative signs at all phases as a diagnostic. Unavailable or uncalibrated readouts retain separate status on each model.

## Forecasts before and after unmodulated calibration

The pre-lock 000 archive contains spatially averaged unrectified subtype activities, sufficient for the four subtype tunings and raw opponent tuning. It lacks the individual values required for neuronal rectification and the full graph states required by the nonlinear flow head. The mean of individually rectified activities cannot be reconstructed from a spatial mean. Neither missing readout has an empirical 000 tuning curve at lock.

The unconditional numeric forecast for these two readouts transfers the **oriented, peak-normalized tuning shape** of the signed opponent. It is a directional transfer prediction in units of the readout's own prospective peak. This assumption supplies no absolute value in decoder or rectified-activity units. The separate conditional forecast uses only each readout's own unmodulated tuning at the matched model, wavelength, step and display. Freeze the tuning outcomes before observing the corresponding candidate responses. At carrier \(f\), display frequency \(F\), gain period \(P\) and Fourier coefficients \(\widehat g_j=P^{-1}\sum_n g_n e^{-2\pi i jn/P}\), evaluate

\[
  \widehat D_{\rm conditional}/T_{\max} =
     \sum_{j=0}^{P-1} |\widehat g_j/\mu|^2 \, T(f+jF/P)/T_{\max} .
\]

The normalization is fixed at the tuning-reference gain \(\mu=11/32\). For a constant RMS-matched control of amplitude \(g_{\rm rms}\), the same rule predicts \((g_{\rm rms}/\mu)^2T(f)\). Eligibility uses its measured control responses; retain the separate predicted and measured ratios. Extend the grid by linear interpolation, odd reflection and display-periodic continuation, enforcing zeros at DC and Nyquist. Any alternative amplitude rule has its own labelled prediction. The conditional scalar predicts the phase mean. Comparing that same number against every phase additionally tests the assumed phase invariance. Failed calibration leaves the conditional prediction undefined and the predeclared transfer forecast intact.

[Reference extraction functions](prospective_readouts.py)
