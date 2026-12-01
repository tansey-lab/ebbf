// Shared by EBBF_TRAIN (one sample) and EBBF_TRAIN_JOINT (one model over every sample).
//
// EBBF_TRAIN keeps its script block inline and untouched: Nextflow hashes a process's
// script *source* (plus the values it references), so even a no-op refactor of that
// block would re-run every completed per-sample training task on `-resume` — and,
// through the new weights paths, all of their inference. EBBF_TRAIN_JOINT renders the
// same script through trainScript(), plus `data.dataset_weighting`;
// tests/test_nextflow_train.py checks the two stay in sync. Directives
// (beforeScript/afterScript) are not hashed, so both processes share those helpers.

// Stage the persistent checkpoint of training run `id` before a task starts (retries).
def stageCheckpointScript(String id) {
    """
        CKPT_SRC='${params.outdir}/checkpoints/${id}/chkpoint.pt'
        if [ -f "\$CKPT_SRC" ]; then
            # A checkpoint half-written by a preempted/killed attempt is a truncated
            # zip with no End-of-Central-Directory record (PK\\x05\\x06). torch.load
            # then raises "PytorchStreamReader failed ... central directory" and
            # crashes on EVERY retry — an unrecoverable loop. Validate before staging
            # (coreutils only, no python: beforeScript runs outside the conda env);
            # quarantine a corrupt file so training restarts clean and afterScript can
            # replace it with a good checkpoint.
            if tail -c 128 "\$CKPT_SRC" | od -An -tx1 | tr -d ' \\n' | grep -q 504b0506; then
                cp "\$CKPT_SRC" prev_checkpoint.pt
                echo "Staged checkpoint from previous attempt"
            else
                echo "WARNING: persistent checkpoint \$CKPT_SRC is corrupt; quarantining and training from scratch"
                mv "\$CKPT_SRC" "\$CKPT_SRC.corrupt" || rm -f "\$CKPT_SRC"
            fi
        fi
        """
}

// Save the checkpoint to its persistent location after each attempt (runs even on
// failure). Writes to a temp file then atomically renames, so an interrupted copy can
// never leave a truncated checkpoint behind (which would poison every future retry).
def saveCheckpointScript(String id) {
    """
        CKPT_DIR='${params.outdir}/checkpoints/${id}'
        mkdir -p "\$CKPT_DIR"
        if [ -f model_output/chkpoint.pt ]; then
            cp model_output/chkpoint.pt "\$CKPT_DIR/.chkpoint.pt.tmp" && mv -f "\$CKPT_DIR/.chkpoint.pt.tmp" "\$CKPT_DIR/chkpoint.pt"
            echo "Saved checkpoint to persistent location"
        fi
        """
}

// meta.id names the training run (wandb id, checkpoint dir); dataset_args is the
// space-separated list of STDataset files handed to `ebbf-train --dataset`.
def trainScript(Map meta, String dataset_args, String process_name) {
    def attn_res = params.attn_resolutions.tokenize(',').collect { v -> v.trim() as int }
    def chan_mult = params.channel_mult.tokenize(',').collect { v -> v.trim() as int }
    def wandb_key = params.wandb_api_key ?: ''
    def model_weights = params.model_weights ?: ''
    // Stable, deterministic run id derived from the output dir basename + sample.
    // Must NOT vary between runs: Nextflow folds the resolved script text into the
    // task hash, so a per-run-random value (e.g. workflow.runName) would change the
    // hash on every `-resume` and force EBBF_TRAIN to re-execute — which rewrites
    // chkpoint.pt and needlessly invalidates all downstream inference.
    def run_id = "${file(params.outdir).name}_${meta.id}"
    """
    mkdir -p model_output

    # Check for checkpoint staged by beforeScript from previous attempt
    # Priority: prev_checkpoint.pt (retry) > model_weights (user-provided)
    RESUME_FLAG=""
    if [ -f "prev_checkpoint.pt" ]; then
        RESUME_FLAG="--resume_from prev_checkpoint.pt"
        echo "Resuming from staged checkpoint"
    elif [ -n "${model_weights}" ]; then
        RESUME_FLAG="--resume_from ${model_weights}"
        echo "Resuming from provided weights: ${model_weights}"
    fi

    # Generate config from params
    cat > train_config.yaml << 'EOFCONFIG'
experiment_name: ${params.experiment_name}
seed: ${params.seed}

data:
  patch_size: ${params.patch_size}
  patch_padding: ${params.patch_padding}
  max_tx: ${params.max_tx}
  dataset_size: ${params.dataset_size}
  dataset_weighting: ${params.dataset_weighting}
  min_nucs: ${params.min_nucs}
  min_tx_factor: ${params.min_tx_factor}
  max_tx_factor: ${params.max_tx_factor}
  oversample_tx_factor: ${params.oversample_tx_factor}
  max_nuc_dropout_prob: ${params.max_nuc_dropout_prob}
  triangle_dirichlet_scale: ${params.triangle_dirichlet_scale}
  max_cell_expansion_factor: ${params.max_cell_expansion_factor}
  max_noise_prob: ${params.max_noise_prob}
  max_noise_scale: ${params.max_noise_scale}

model:
  conditioned: nuc
  img_resolution: ${params.img_resolution}
  in_channels: ${params.in_channels}
  model_channels: ${params.model_channels}
  out_channels: ${params.out_channels}
  num_blocks: ${params.num_blocks}
  attn_resolutions: ${attn_res}
  dropout: ${params.dropout}
  channel_mult: ${chan_mult}
  channel_mult_emb: ${params.channel_mult_emb}
  channels_per_head: ${params.channels_per_head}
  nuc_channel_frac: ${params.nuc_channel_frac}
  splat: true
  pred_noise: ${params.pred_noise}

optim:
  optimizer: AdamW
  lr: ${params.lr}
  beta1: 0.9
  beta2: 0.999
  clip_grad: ${params.clip_grad}
  eps: 1.0e-8
  use_scaler: false

train:
  use_ema: true
  ema_warmup_epochs: 100
  save_freq: 1
  batch_size: ${params.batch_size}
  n_epochs: ${params.n_epochs}
  grad_accum_steps: ${params.grad_accum_steps}
  time_skew: ${params.time_skew}
  num_workers: ${params.train_num_workers}
  wandb_enabled: ${params.wandb_enabled}
  noise_scale_factor: ${params.noise_scale_factor}

infer:
  tx_fname: null
  batch_size: ${params.infer_batch_size}
  model_checkpoint: null
  atol: 1.0e-5
  rtol: 1.0e-5
  device: ${params.infer_device}
EOFCONFIG

    # Set wandb API key if provided
    if [ -n "${wandb_key}" ]; then
        export WANDB_API_KEY="${wandb_key}"
    fi

    # Consistent run ID across retries/resumes so wandb resumes the same run
    # (and so this value never varies the Nextflow task hash — see run_id above).
    export WANDB_RUN_ID="${run_id}"
    export WANDB_RESUME="allow"

    ebbf-train --config train_config.yaml --dataset ${dataset_args} --output_dir model_output \$RESUME_FLAG

    cat <<-END_VERSIONS > versions.yml
"${process_name}":
    ebbf: \$(python -c "import ebbf; print(ebbf.__version__)" 2>/dev/null || echo "1.0.0")
END_VERSIONS
    """
}

process EBBF_TRAIN {
    tag "$meta.id"
    label 'process_high'
    label 'process_gpu'

    errorStrategy 'retry'
    maxRetries 10

    // Stage the checkpoint left by a previous attempt (for retries), and save it back
    // after each attempt; see stageCheckpointScript / saveCheckpointScript.
    beforeScript { stageCheckpointScript(meta.id) }
    afterScript { saveCheckpointScript(meta.id) }

    input:
    tuple val(meta), path(dataset)

    output:
    tuple val(meta), path("model_output"), emit: model
    tuple val(meta), path("model_output/chkpoint.pt"), emit: weights
    path "versions.yml"                  , emit: versions

    script:
    def attn_res = params.attn_resolutions.tokenize(',').collect { v -> v.trim() as int }
    def chan_mult = params.channel_mult.tokenize(',').collect { v -> v.trim() as int }
    def wandb_key = params.wandb_api_key ?: ''
    def model_weights = params.model_weights ?: ''
    // Stable, deterministic run id derived from the output dir basename + sample.
    // Must NOT vary between runs: Nextflow folds the resolved script text into the
    // task hash, so a per-run-random value (e.g. workflow.runName) would change the
    // hash on every `-resume` and force EBBF_TRAIN to re-execute — which rewrites
    // chkpoint.pt and needlessly invalidates all downstream inference.
    def run_id = "${file(params.outdir).name}_${meta.id}"
    """
    mkdir -p model_output

    # Check for checkpoint staged by beforeScript from previous attempt
    # Priority: prev_checkpoint.pt (retry) > model_weights (user-provided)
    RESUME_FLAG=""
    if [ -f "prev_checkpoint.pt" ]; then
        RESUME_FLAG="--resume_from prev_checkpoint.pt"
        echo "Resuming from staged checkpoint"
    elif [ -n "${model_weights}" ]; then
        RESUME_FLAG="--resume_from ${model_weights}"
        echo "Resuming from provided weights: ${model_weights}"
    fi

    # Generate config from params
    cat > train_config.yaml << 'EOFCONFIG'
experiment_name: ${params.experiment_name}
seed: ${params.seed}

data:
  patch_size: ${params.patch_size}
  patch_padding: ${params.patch_padding}
  max_tx: ${params.max_tx}
  dataset_size: ${params.dataset_size}
  min_nucs: ${params.min_nucs}
  min_tx_factor: ${params.min_tx_factor}
  max_tx_factor: ${params.max_tx_factor}
  oversample_tx_factor: ${params.oversample_tx_factor}
  max_nuc_dropout_prob: ${params.max_nuc_dropout_prob}
  triangle_dirichlet_scale: ${params.triangle_dirichlet_scale}
  max_cell_expansion_factor: ${params.max_cell_expansion_factor}
  max_noise_prob: ${params.max_noise_prob}
  max_noise_scale: ${params.max_noise_scale}

model:
  conditioned: nuc
  img_resolution: ${params.img_resolution}
  in_channels: ${params.in_channels}
  model_channels: ${params.model_channels}
  out_channels: ${params.out_channels}
  num_blocks: ${params.num_blocks}
  attn_resolutions: ${attn_res}
  dropout: ${params.dropout}
  channel_mult: ${chan_mult}
  channel_mult_emb: ${params.channel_mult_emb}
  channels_per_head: ${params.channels_per_head}
  nuc_channel_frac: ${params.nuc_channel_frac}
  splat: true
  pred_noise: ${params.pred_noise}

optim:
  optimizer: AdamW
  lr: ${params.lr}
  beta1: 0.9
  beta2: 0.999
  clip_grad: ${params.clip_grad}
  eps: 1.0e-8
  use_scaler: false

train:
  use_ema: true
  ema_warmup_epochs: 100
  save_freq: 1
  batch_size: ${params.batch_size}
  n_epochs: ${params.n_epochs}
  grad_accum_steps: ${params.grad_accum_steps}
  time_skew: ${params.time_skew}
  num_workers: ${params.train_num_workers}
  wandb_enabled: ${params.wandb_enabled}
  noise_scale_factor: ${params.noise_scale_factor}

infer:
  tx_fname: null
  batch_size: ${params.infer_batch_size}
  model_checkpoint: null
  atol: 1.0e-5
  rtol: 1.0e-5
  device: ${params.infer_device}
EOFCONFIG

    # Set wandb API key if provided
    if [ -n "${wandb_key}" ]; then
        export WANDB_API_KEY="${wandb_key}"
    fi

    # Consistent run ID across retries/resumes so wandb resumes the same run
    # (and so this value never varies the Nextflow task hash — see run_id above).
    export WANDB_RUN_ID="${run_id}"
    export WANDB_RESUME="allow"

    ebbf-train --config train_config.yaml --dataset ${dataset} --output_dir model_output \$RESUME_FLAG

    cat <<-END_VERSIONS > versions.yml
"${task.process}":
    ebbf: \$(python -c "import ebbf; print(ebbf.__version__)" 2>/dev/null || echo "1.0.0")
END_VERSIONS
    """
}

// One model trained on every sample's dataset (--joint_training). Each patch is drawn
// from a randomly chosen dataset and genes are mapped into the union gene panel (see
// ebbf-train --dataset). The datasets all arrive named stdata.npz, so each is staged
// in its own numbered directory.
process EBBF_TRAIN_JOINT {
    tag "$meta.id"
    label 'process_high'
    label 'process_gpu'

    errorStrategy 'retry'
    maxRetries 10

    beforeScript { stageCheckpointScript(meta.id) }
    afterScript { saveCheckpointScript(meta.id) }

    input:
    tuple val(meta), path(datasets, stageAs: 'datasets/ds?/*')

    output:
    tuple val(meta), path("model_output"), emit: model
    tuple val(meta), path("model_output/chkpoint.pt"), emit: weights
    path "versions.yml"                  , emit: versions

    script:
    trainScript(meta, datasets.collect { f -> f.toString() }.join(' '), task.process)
}
