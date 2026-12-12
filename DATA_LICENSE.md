# Speech data attribution and license

The speech inputs in `data/wav/` are derivatives of the LibriSpeech ASR corpus,
test-clean partition, OpenSLR resource SLR12.

Source: https://www.openslr.org/12/

Corpus authors: Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur.
The OpenSLR resource credits Vassil Panayotov, with assistance from Daniel Povey,
for preparing the corpus from LibriVox read audiobooks.

Source publication: V. Panayotov et al., "Librispeech: An ASR corpus based on
public domain audio books," ICASSP, 2015, pp. 5206-5210.
https://doi.org/10.1109/ICASSP.2015.7178964

The source corpus is released under the Creative Commons Attribution 4.0
International license (CC BY 4.0). The included processed speech derivatives are
distributed under that license. License text and terms:
https://creativecommons.org/licenses/by/4.0/

Modifications: deterministic speaker and utterance selection; conversion to mono
where necessary; resampling from 16 kHz to 8 kHz; central five-second cropping;
mean removal; peak normalization to 0.95; storage as floating-point WAV files.
The exact original archive paths, original-file SHA-256 values, and prepared-file
SHA-256 values are supplied in `data/manifest.csv`. Four clips are designated
pilot and twenty are designated main experiment (`analysis`).

For bit-exact input recovery, the WAV PEAK creation timestamp was restored
against each originally recorded full-file SHA-256. This restores header
metadata only and does not change any audio sample bytes. The procedure and
per-file records are in `verification/`.

No endorsement by the corpus authors or data hosts is implied. This notice
describes the speech data; it does not change the licenses of third-party
software dependencies or assign a new license to the study's original code.
