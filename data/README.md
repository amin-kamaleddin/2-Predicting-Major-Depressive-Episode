# 2023 NSDUH public-use files

The Substance Abuse and Mental Health Services Administration (SAMHSA), Center for Behavioral Health Statistics and Quality, provides the [2023 National Survey on Drug Use and Health public-use files](https://www.samhsa.gov/data/data-we-collect/nsduh-national-survey-drug-use-and-health/datafiles/2023).

The analysis reads the **version 2 delimited file** directly from the ZIP. To obtain fresh copies, select **Delimited**, **Codebook** and **Data Users’ Guide** on the SAMHSA page or use the links below. Save the files in this directory with their original names.

- [Delimited data, version 2](https://www.samhsa.gov/data/system/files/media-puf-file/nsduh-2023-ds0001-bndl-data-tsv_v2.zip) contains `NSDUH_2023_Tab.txt`.
- [Public Use File Codebook, version 2](https://www.samhsa.gov/data/system/files/media-puf-file/nsduh-2023-ds0001-info-codebook_v2.pdf) defines the survey variables and response codes.
- [Public Use File Data Users’ Guide](https://www.samhsa.gov/data/sites/default/files/reports/rpt56198/2023-nsduh-puf-data-users-guide.pdf) describes the survey design and weighting.

Run `shasum -a 256 -c SHA256SUMS` or `sha256sum -c SHA256SUMS` from this directory to compare your copies with the files used for the analysis.

## Reuse

The [HHS dataset record](https://catalog.data.gov/dataset/nsduh-public-use-data-2023) lists unrestricted access and use for these files. SAMHSA provides the data and documentation under its own terms. The repository’s code license does not cover them. Credit SAMHSA and observe the [publication reuse conditions](https://library.samhsa.gov/help), including restrictions on distribution for a fee and any third-party rights.
