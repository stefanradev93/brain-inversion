# Inverting Brains

This repository contains the code used for the paper **“Inverting Foundation Models of Brain Function with Simulation-Based Inference.”**

The project combines controllable headline generation, TRIBEv2 brain-response prediction, and simulation-based inference to recover latent linguistic properties from synthetic brain activity. The inferred parameters are:

- valence
- arousal
- dominance
- subjectivity
- certainty
- formality

The overall workflow is shown below.

<p align="center">
  <img src="model-overview.png" width="900">
</p>

The repository includes code for:

- generating parameter-controlled headline sets using Nano or Gemma,
- run cycle consistency check on generated headlines using Nano
- converting stimuli into TRIBEv2-compatible event representations,
- training brain-response summary networks,
- estimating posterior distributions over the latent headline parameters.

The implementation builds on [TRIBEv2](https://github.com/facebookresearch/tribev2).

## Citation

Please cite the paper when using this code:

```bibtex
@inproceedings{bracher2026inverting,
title={Inverting Foundation Models of Brain Function with Simulation-Based Inference},
author={Niels Leif Bracher and Xavier Intes and Stefan T. Radev},
booktitle={ICML 2026 Workshop on Structured Probabilistic Inference {\&} Generative Modeling},
year={2026},
url={https://openreview.net/forum?id=x65JsWUlig}
}

