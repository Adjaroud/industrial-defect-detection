# Licenses and attribution

## Code

The [MIT license](LICENSE) covers the original industrial-defect-detection code, copyright © 2026 Adam Djaroud. Third-party dependencies and their pretrained weights have their own terms.

## Dataset and experiment exports

Kolektor Surface-Defect Dataset 2 (KolektorSDD2) is published by ViCoS Lab under CC BY-NC-SA 4.0. Kolektor Group d.o.o. supplied and annotated the production items. Cite Jakob Božič, Domen Tabernik and Danijel Skočaj, *Mixed supervision for surface-defect detection: From weakly to fully supervised learning*, Computers in Industry 129, 103459 (2021), DOI 10.1016/j.compind.2021.103459. The publisher provides a contact for commercial use. [Dataset and license](https://www.vicos.si/resources/kolektorsdd2/) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) · [Dataset paper](https://prints.vicos.si/publications/385)

The audit and split manifests, per-image score exports and aggregate figures are research derivatives. The manifests add identifiers, split assignments, counts and pixel fingerprints. The prediction exports add model scores, decisions and summary counts. They contain no source images or masks and are provided under CC BY-NC-SA 4.0 for any dataset-derived content subject to the dataset terms. Attribution to ViCoS Lab and Kolektor Group is retained here. The MIT grant covers the original code.

## Local artifacts

The local development archive retains the original reports, figures, checkpoints, optimizer states, images, masks and image-based example sheets. The six English reports consolidate those studies and link to the original numeric evidence. The presentation figures are regenerated from existing exports. Hashes and paths in the sealed protocol are preserved, including the references to checkpoints needed for exact inference.

ImageNet initialization uses TorchVision's ResNet18 `IMAGENET1K_V1`. The copy excludes both the downloaded initialization and the project weights trained on KolektorSDD2. Any separate release of weights or dataset visualizations should check the applicable terms for that specific material. [TorchVision model documentation](https://docs.pytorch.org/vision/0.24/models.html) · [KolektorSDD2 dataset terms](https://www.vicos.si/resources/kolektorsdd2/)
