# CLASP

Code for "CLASP: CLIP-Aligned Semantic Poisoning for Class-Dispersive Misclassification", by Agamya Jain, Nikhil Gupta, Anukriti Kaushal, Rajeev Kumar and Altaf Hussain.

- Paper, WiCV workshop at ECCV 2026: [CLASP_paper_ECCV2026.pdf](CLASP_paper_ECCV2026.pdf), also on [OpenReview](https://openreview.net/pdf?id=51OzilqKjs)
- Poster for WiCV: [CLASP_poster_ECCV2026.pdf](CLASP_poster_ECCV2026.pdf)
- Abstract, WiML workshop at NeurIPS 2026 (poster): https://openreview.net/pdf?id=0hZSs5giHd

[![CLASP poster from WiCV at ECCV 2026](poster.png)](CLASP_poster_ECCV2026.pdf)

## What it does

Most backdoor attacks send every triggered image to one target class, which makes them easier to spot. CLASP spreads the wrong predictions over several related classes instead. On CIFAR-10, a car with the trigger gets classified as a cat, ship or truck.

A small generator makes the trigger, and Grad-CAM limits it to the part of the image the classifier looks at. CLIP text embeddings of the three target classes guide the poisoned features. After each epoch the loss gives more weight to the classes that were hit less often. Only 30 training images are poisoned.

## Running it

```
pip install -r requirements.txt
python clasp.py --quick    # 30 epochs, to check the setup
python clasp.py            # 200 epochs
```

CIFAR-10 and CLIP ViT-B/32 download on the first run. A GPU is needed in practice. Logs, sample images and weights go to `runs/`.

`--loss paper` uses the loss terms as written in the paper (Eq. 10 and 11). The default uses a logit-normalised version of them. `--seed` changes the seed.

## Results

One run of 200 epochs with the default settings. Attack success is measured on 1,000 test cars that were not used in training.

| Metric | This code |
|---|---|
| Clean accuracy | 95.5% |
| Attack success on unseen cars | 70.3% |
| Dispersibility score | 0.80 |
| PSNR | 31.3 dB |
| Cars sent to a target class without the trigger | 1.6% |

This is a later version of the code, and these numbers are lower than the ones in the paper (99.93% attack success, 0.921 dispersibility, 36.78 dB PSNR). Attack success also moves a lot between epochs, so one run is only a rough estimate.

## Citation

```
@inproceedings{jain2026clasp,
  title     = {CLASP: CLIP-Aligned Semantic Poisoning for Class-Dispersive Misclassification},
  author    = {Jain, Agamya and Gupta, Nikhil and Kaushal, Anukriti and Kumar, Rajeev and Hussain, Altaf},
  booktitle = {Women in Computer Vision Workshop at ECCV},
  year      = {2026}
}
```

This is research code for studying backdoor attacks and defences on public datasets.
