# Inference: regenerate the model outputs from H&E

Run this once per model and fold. With the released weights the
outputs are deterministic (`--eval`, `--no_flip`, batch size 1).

## 1. Get the weights
```
./fetch_weights.sh            # downloads the archive + sha256-verifies against WEIGHTS_MANIFEST.csv
```
This lays the 25 generators out as `weights/<name>/latest_net_G.pth`, where `<name>` is the
checkpoint name `test.py` expects:

| Released file | `--name` | `--model` |
|---|---|---|
| VirtualPNN-P+AV_Fold{k}_net_G.pth | VirtualPNN_AV6_Fold{k} | virtualpnn |
| VirtualPNN-P_Fold{k}_net_G.pth | VirtualPNN_noAV_Fold{k} | virtualpnn |
| CUT_Fold{k}_net_G.pth | CUT_Fold{k} | virtualpnn |
| AI-FFPE_Fold{k}_net_G.pth | AIFFPE_Fold{k} | virtualpnn |
| CycleGAN_Fold{k}_net_G.pth (= G_A) and CycleGAN_Fold{k}_net_G_B.pth | CycleGAN_Fold{k} | cycle_gan |

`--model cycle_gan` in test mode loads both generators, `G_A` (H&E to virtual aggrecan) and `G_B` (the reverse
direction), so the archive holds both and `fetch_weights.sh` writes them as `latest_net_G_A.pth` and
`latest_net_G_B.pth`. The virtual stain is `fake_B`.

## 2. Run the generator (main model, fold 1 shown; verbatim in `scripts/TEST_VirtualPNN_AV6_Fold1.sh`)

`--dataroot` is reproduced as the authors ran it and points at their cross-validation splits;
substitute your own directory in the CUT layout (`testA/` H&E, `testB/` aggrecan). `--num_test`
is the size of that fold's test split; set it to your own count. To run on images that have no
paired aggrecan channel, use `infer.py` instead; see the [README](../README.md).
```
RDIR=results/VirtualPNN_AV6_Fold1
python test.py \
  --dataroot ../PNN_finetune/cv_splits_AV6/fold_1 \
  --name VirtualPNN_AV6_Fold1 --checkpoints_dir weights \
  --model virtualpnn --CUT_mode CUT --epoch latest --phase test --eval --no_flip \
  --load_size 256 --crop_size 256 --batch_size 1 --num_test 2005 --results_dir $RDIR
```
Baselines and the ablation use the same call with their `--name`/`--model` from the table
(CycleGAN: `--model cycle_gan`). The scripts in `scripts/` are reproduced as they were run. After
`test.py` they call stitching and signal steps (`../reconstruct_noa.py`, `../vessel_signal.py`) that
belong to the study's analysis and are not part of this repository; the analysis scripts are
available from the corresponding authors on request.

## 3. FID
```
python -m pytorch_fid $RDIR/test_latest/images/fake_B $RDIR/test_latest/images/real_B
```

## 4. Your own H&E
To apply the model to your own H&E, use `infer.py`. It takes ordinary image files and does not need the
`testA`/`testB` layout or a ground-truth aggrecan channel.
