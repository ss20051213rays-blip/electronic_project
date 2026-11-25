# DEPRECATED FOR STAGE 2: Stage 2 strictly forbids structured pruning (--structured_prune).
# Use start_finetune_mono.ps1 instead for grayscale domain adaptation on Windows RTX 5070.
Write-Warning "start_training.ps1 is deprecated (uses --structured_prune 0.3, forbidden in Stage 2). Use .\start_finetune_mono.ps1 instead."
exit 1
