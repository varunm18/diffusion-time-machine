"""Date-conditioned Stable Virtual Camera (SEVA).

Requires SEVA installed via ``scripts/seva/setup_seva.sh`` (``seva`` extra). The date embedding and the LoRA
layers it uses are shared with MVGenMaster and live in ``timemachine.conditioning``.

dated_seva       SEVA wrapper adding the date embedding to the timestep embedding
grad_checkpoint  gradient checkpointing for SEVA's UNet blocks
finetune         freeze SEVA + add adapters; save/load the trained parameters
loading          load SEVA, VAE and CLIP from a local Hugging Face cache
inference        generate target views for one sample with SEVA's sampler
"""
