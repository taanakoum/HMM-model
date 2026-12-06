<!-- VLT-HMM master spec, §37–39. Verbatim from the user's master prompt; read docs/vlt-hmm/INDEX.md and REPO_RECONCILIATION.md first. -->

# 37. SOFTWARE ARCHITECTURE

Inspect existing repository structure before creating new files.

Preserve working components and avoid duplicate implementations.

The following is a suggested logical organization, not a requirement to reorganize unrelated files.

    src/
      data/
        nonastreda_dataset.py
        dataset_manifest.py
        grouped_splits.py
        causal_alignment.py
        preprocessing.py
        trajectory_collator.py
        augmentation.py

      features/
        temporal_statistics.py
        spectral_features.py
        cross_channel.py
        causal_history.py
        timestamp_encoding.py

      models/
        encoders/
          mantis_encoder.py
          patchtst_encoder.py
          cross_channel_attention.py
          temporal_moe.py
          dinov2_encoder.py
          qwen_encoder.py

        adapters/
          modality_adapter.py
          token_pooling.py
          condition_film.py

        robustness/
          modality_masks.py
          missing_tokens.py
          modality_dropout.py
          structured_outages.py
          reliability.py

        fusion/
          f0_gated_pooling.py
          f1_bottleneck.py
          f2_time_centric.py
          f3_hybrid_fusion.py

        hmm/
          state_space.py
          transition_generator.py
          observation_model.py
          forward_filter.py
          first_passage.py

        heads/
          unimodal_head.py
          fused_head.py
          probabilistic_rul.py

        vlt_hmm.py

      losses/
        probabilistic_rul.py
        event_likelihood.py
        expert_balance.py
        adaptive_gradient.py
        cross_branch_consistency.py
        modality_distillation.py
        physical_consistency.py

      training/
        stage1_temporal.py
        stage2_fusion.py
        stage3_hmm.py
        stage4_joint.py
        checkpoint_manager.py

      evaluation/
        grouped_cv.py
        modality_ablation.py
        corruption_benchmark.py
        calibration.py
        visualization.py

      tests/
        test_data_integrity.py
        test_data_leakage.py
        test_tensor_shapes.py
        test_modality_masks.py
        test_missing_modalities.py
        test_gradient_balance.py
        test_hmm_transitions.py
        test_hmm_filtering.py
        test_first_passage.py
        test_checkpoint_reproducibility.py

Use explicit typed interfaces and configuration-driven module construction.

Do not hardcode paths, tool IDs, number of channels or encoder dimensions.

---

# 38. REFERENCE CONFIGURATION

Implement a configuration system supporting the following initial values.

    experiment:
      name: VLT_HMM_CORE
      seed: 42

    data:
      dataset: NONASTREDA
      group_column: tool_id
      split_method: nested_grouped_cv
      outer_folds: 5
      inner_folds: 4
      window_length: 256
      normalize_on_training_only: true
      causal_alignment: true
      use_tool_id_embedding: false

    temporal:
      backbone: patchtst
      hidden_dim: 128
      patch_length: 32
      patch_stride: 16
      num_layers: 3
      num_heads: 4
      ff_dim: 256
      dropout: 0.10
      cross_channel_attention: true
      chronological_tokens: 12
      statistical_features: false
      fft_features: false
      causal_history: false

      moe:
        enabled: false
        num_experts: 4
        top_k: 2
        expert_hidden_dim: 64
        balance_weight: 0.01

    vision:
      backbone: dinov2
      image_size: 224
      frozen: true
      use_provided_images: true
      generate_spectral_images: false
      local_tokens: 16
      global_tokens: 1

    language:
      backbone: qwen3
      frozen: true
      max_tokens: 128
      use_provided_text: true
      generate_text_from_signals: false
      pooled_tokens: 4

    adapters:
      output_dim: 64
      hidden_dim: 128
      dropout: 0.15
      layer_norm: true

    conditions:
      embedding_dim: 16
      temporal_film: true
      vision_film: false
      text_film: false

    fusion:
      type: F2
      hidden_dim: 64
      num_heads: 4
      num_layers: 1
      dropout: 0.15
      temporal_anchor: true
      fallback_query: true
      reliability_gating: true
      token_count_correction: true
      mask_missing_content: true

    robustness:
      learnable_missing_tokens: true
      quality_features: true
      freshness_tracking: true
      modality_dropout: true
      structured_outages: true

      subset_probabilities:
        TVK: 0.40
        TV: 0.12
        TK: 0.12
        VK: 0.08
        T: 0.12
        V: 0.08
        K: 0.08

      all_missing_behavior: hmm_predict_only

    hmm:
      type: factorial_continuous_time
      degradation_states: 4
      operating_regimes: 3
      absorbing_failure: true
      monotonic_degradation: true
      use_filtered_posterior: true
      transition_covariates: operating_conditions
      exposure_clock: accumulated_cutting_time
      prevent_repeated_historical_evidence: true

    rul:
      probabilistic: true
      distribution: lognormal
      neural_state_mixture: true
      first_passage: true
      prediction_only_head: false

    loss:
      point: 0.50
      event: 0.20
      unimodal: 0.20
      fusion_auxiliary: 0.20
      cross_branch_consistency: 0.05
      modality_distillation: 0.00
      expert_balance: 0.01
      physical_consistency: 0.00

    age:
      enabled: false
      reference: temporal_adapter
      gamma: 0.5
      ema_beta: 0.95
      min_scale: 0.5
      max_scale: 2.0
      skip_when_reference_missing: true

    training:
      optimizer: AdamW
      weight_decay: 0.001
      gradient_clip: 1.0
      early_stopping_patience: 10
      stage1_max_epochs: 60
      stage2_max_epochs: 40
      stage3_max_epochs: 40
      stage4_max_epochs: 20

The initial configuration deliberately disables several experimental enhancements.

Implement them, test them, and activate them through controlled ablations rather than introducing all complexity into the first experiment.

Verify every proposed default against the actual repository and dataset.

---

# 39. MANDATORY UNIT AND INTEGRATION TESTS

Implement automated tests before claiming the architecture is operational.

## 39.1 Data integrity

Verify:

- All ten physical tools are correctly identified.
- Train, validation and test tool IDs are disjoint.
- Chronological ordering is correct.
- Exposure intervals are nonnegative.
- Future images and text cannot align to earlier observations.
- Preprocessing is fitted on permitted training data only.
- Target units are consistent.
- Censoring semantics are preserved.
- Padding does not contribute to any loss.
- Windows never cross unrelated tool trajectories.

## 39.2 Encoder and adapter tests

Verify:

- Arbitrary supported channel count C.
- Correct patch count.
- Correct patch tensor shape.
- Correct positional embeddings.
- Correct channel masks.
- Correct adapter output dimensions.
- Valid token pooling.
- No NaNs with constant signals.
- No NaNs with missing channels.
- Frozen parameters remain unchanged.
- Text padding cannot affect pooled representations.

## 39.3 Missing-modality tests

Test every effective mask:

[1,1,1]

[1,1,0]

[1,0,1]

[0,1,1]

[1,0,0]

[0,1,0]

[0,0,1]

[0,0,0].

Verify:

- Missing content attention weight is zero.
- Surviving attention weights sum to one.
- Temporal fallback query works.
- All-missing input does not call an empty softmax.
- All-missing input follows HMM prediction-only logic.
- Missing tokens cannot fabricate measurement evidence.
- Derived temporal features disappear during strict temporal dropout.
- Repeated historical observations cannot repeatedly generate standalone fresh evidence.

Add an invariance test:

When a modality is masked, arbitrarily changing its hidden underlying input must not change the model prediction, assuming all permitted metadata and other inputs remain fixed.

## 39.4 MoE tests

Verify:

- Exactly k experts selected when valid.
- Selected weights sum to one.
- Nonselected weights equal zero.
- Router gradients are finite.
- Expert-balance loss is differentiable.
- Hard utilization statistics are correct.
- No expert collapse without detection.

## 39.5 AGE tests

Verify:

- Correct reference gradient group.
- Correct gradient norm computation.
- Correct rescaling coefficient.
- Scaling remains within configured bounds.
- Frozen backbone gradients are not required.
- Missing temporal reference does not suppress all learning.
- No valid branch observations implies no branch modulation.
- No NaNs or infinite gradients.
- Shared fusion and HMM gradients are not unintentionally rescaled.

## 39.6 CCL and distillation tests

Verify:

- Missing modality pairs excluded.
- Zero valid pairs returns zero.
- Reliability weights are applied correctly.
- Teacher gradients detached.
- Teacher does not access future information.
- Dropped inputs cannot enter student pathways.

## 39.7 HMM tests

Verify:

- Q rows sum to zero.
- Off-diagonal Q entries are nonnegative.
- Prohibited instantaneous transitions are zero.
- Failure state is absorbing.
- P_HMM rows sum to one.
- P_HMM entries are nonnegative within tolerance.
- P_HMM(0) equals identity.
- Filtered posteriors sum to one.
- All-missing filtering equals prediction-only propagation.
- Survival conditioning behaves correctly.
- Sequence padding does not advance the HMM.
- Future observations cannot alter earlier filtered predictions.

Add a prefix-invariance test:

Running the model on the first j observations must produce the same filtered prediction at j as running it on the complete trajectory, with identical evaluation-mode settings.

## 39.8 First-passage tests

Verify:

- S_Y(0) = 1 conditional on survival.
- Survival is nonincreasing.
- Failure CDF is nondecreasing.
- Probabilities remain between zero and one.
- Expected first-passage time is nonnegative.
- Numerical linear solves are stable.
- Absorption assumptions are satisfied.
- Quantiles are correctly ordered.

Compare first-passage analytical expectations with a simple simulated CTMC test case.

## 39.9 End-to-end tests

Verify:

- Stage 1 checkpoint loads into Stage 2.
- Stage 2 checkpoint loads into Stage 3.
- Stage 3 checkpoint supports every modality mask.
- Training can complete a small smoke-test run.
- Inference works without labels.
- Saved and reloaded checkpoints produce equivalent deterministic predictions.
- Every required metric is computed.
- Out-of-fold predictions contain the expected test tools only.

Do not mark unexecuted tests as passed.
