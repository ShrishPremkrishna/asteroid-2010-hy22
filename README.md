# Diffuse light around the asteroid 2010 HY22 after its 2023 perihelion

**Shrish Premkrishna** · 22 December 2026

[Read the note](note.pdf) · [LaTeX source](note.tex) · [Every ZTF image used](frames.csv) · [Checksums](SHA256SUMS)

Images from one telescope, the Zwicky Transient Facility (ZTF), show diffuse light around the near-Earth asteroid 2010 HY22 in July and August 2023. If it is dust, the object is an active comet. Adrien Coffinet [had already suspected that](https://people.ast.cam.ac.uk/~jds/perother.htm) from its motion. The same view returns in July to September 2030, and its position in 2028 and 2029 tests the motion sooner.

![2010 HY22, stars, ordinary asteroids and empty sky, stacked the same way](coma.png)

* **Proven, if eight positions from 2015 are right:** infrared light seen in 2010 was 3.5 arcseconds from where gravity puts the object. Without those eight there is no significant shift.
* **Likely:** the 2023 light belongs to the object and is dust. The body itself had moved in 2010.
* **Unproven:** the cause, why the light lies mostly to the south, and whether the push is steady.

AI systems did the searching, analysis, checking and writing. A different AI model rebuilt the glow from the raw images with its own code before release. No human expert has reviewed this.

## If you doubt it, open these first

All are 30-second r-band images from the [ZTF archive at IRSA](https://irsa.ipac.caltech.edu/Missions/ztf.html). [frames.csv](frames.csv) gives, for every image, the archive name, field, CCD, quadrant and predicted position (ICRS degrees, at mid-exposure). The first five are one night, one detector quadrant, when the excess was largest. No single image shows the light clearly: it is 2 to 4 times the noise in the best ones, so stack them.

| Archive name | Night | RA | Dec |
|---|---|---|---|
| `ztf_20230719482951_000744_zr_c01_o_q4_sciimg.fits` | 2023-07-19 | 86.080019 | 44.686062 |
| `ztf_20230719485359_000744_zr_c01_o_q4_sciimg.fits` | 2023-07-19 | 86.082466 | 44.686862 |
| `ztf_20230719487755_000744_zr_c01_o_q4_sciimg.fits` | 2023-07-19 | 86.084901 | 44.687659 |
| `ztf_20230719490162_000744_zr_c01_o_q4_sciimg.fits` | 2023-07-19 | 86.087336 | 44.688455 |
| `ztf_20230719492558_000744_zr_c01_o_q4_sciimg.fits` | 2023-07-19 | 86.089782 | 44.689255 |
| `ztf_20230804495093_000746_zr_c10_o_q1_sciimg.fits` | 2023-08-04 | 102.646159 | 48.811888 |
| `ztf_20230812495706_000747_zr_c14_o_q3_sciimg.fits` | 2023-08-12 | 110.930000 | 50.087612 |
| `ztf_20230829497037_000784_zr_c02_o_q4_sciimg.fits` | 2023-08-29 | 127.726556 | 51.424281 |

Then compare the rows of `frames.csv` marked `absent`: the same field, CCD, quadrant and position on nights when the object was elsewhere. For ordinary asteroids handled the same way (rows marked `control`), begin with 377210 and 612800.

Points we would press on ourselves: the light is lopsided toward the south and we cannot explain it well; how much of the central light is the bare asteroid depends on the shape assumed for the glow; we chose the 3 to 8 arcsecond measure after seeing the glow; and all of it is one telescope, low in the sky.

## Repeat it

```sh
pip install -r requirements.txt
export ASSIST_DIR=/folder/with/ephemerides
sh verify.sh          # add --full for the ordinary asteroids
```

* `coma.py` needs no orbit code. It downloads the ZTF cutouts listed in `frames.csv`, measures the light and draws the first figure. The archive limits heavy use, so it takes two files at a time.
* `hy22.py` fits the orbit to positions from the Minor Planet Center, measures the 2010 Pan-STARRS1 and WISE images and draws the second figure. It also repeats the fit using only positions reported to the Minor Planet Center. It needs [de440.bsp](https://ssd.jpl.nasa.gov/ftp/eph/planets/bsp/de440.bsp) (120 MB) and [sb441-n16.bsp](https://ssd.jpl.nasa.gov/ftp/eph/small_bodies/asteroids_de441/sb441-n16.bsp) (646 MB) in `ASSIST_DIR`.
* `expected/` holds what both programs printed here. Archives and reported positions can change.
* `wise_controls.csv` lists the 881 asteroids behind the comparison with WISE: number of 2010 positions, mean offset east and north, scatter, and orbit error, in arcseconds. Not included: the program for that survey, the test without reference images, the fading rate and dust amounts, the size estimate, the 2023 dust models, the stack of 33 ordinary asteroids behind the 0.5-arcsecond WISE correction, the fit without the 2015 positions, and the 2114 distance.

## Licences and credits

[CC BY 4.0](LICENSE-PAPER.txt) covers our text, our derived numbers (including `frames.csv`, `wise_controls.csv` and `expected/`) and our drawing of the figures. The ZTF, Pan-STARRS1 and WISE image data shown in the figures, and the positions from the Minor Planet Center, stay under their owners' terms and need the credits below. The code is [MIT](LICENSE-CODE.txt). No archive file is copied here.

* **ZTF:** Based on observations obtained with the Samuel Oschin Telescope 48-inch and the 60-inch Telescope at the Palomar Observatory as part of the Zwicky Transient Facility project. ZTF is supported by the National Science Foundation under Grants No. AST-1440341 and AST-2034437 and a collaboration including current partners Caltech, IPAC, the Oskar Klein Center at Stockholm University, the University of Maryland, University of California, Berkeley, the University of Wisconsin at Milwaukee, University of Warwick, Ruhr University, Cornell University, Northwestern University and Drexel University. Operations are conducted by COO, IPAC, and UW.
* **Pan-STARRS1:** The Pan-STARRS1 Surveys (PS1) and the PS1 public science archive have been made possible through contributions by the Institute for Astronomy, the University of Hawaii, the Pan-STARRS Project Office, the Max-Planck Society and its participating institutes, the Max Planck Institute for Astronomy, Heidelberg and the Max Planck Institute for Extraterrestrial Physics, Garching, The Johns Hopkins University, Durham University, the University of Edinburgh, the Queen's University Belfast, the Harvard-Smithsonian Center for Astrophysics, the Las Cumbres Observatory Global Telescope Network Incorporated, the National Central University of Taiwan, the Space Telescope Science Institute, the National Aeronautics and Space Administration under Grant No. NNX08AR22G issued through the Planetary Science Division of the NASA Science Mission Directorate, the National Science Foundation Grant No. AST-1238877, the University of Maryland, Eotvos Lorand University (ELTE), the Los Alamos National Laboratory, and the Gordon and Betty Moore Foundation.
* **WISE:** This publication makes use of data products from the Wide-field Infrared Survey Explorer, which is a joint project of the University of California, Los Angeles, and the Jet Propulsion Laboratory/California Institute of Technology, funded by the National Aeronautics and Space Administration.
* **IRSA:** This research has made use of the NASA/IPAC Infrared Science Archive, which is funded by the National Aeronautics and Space Administration and operated by the California Institute of Technology.
* **Minor Planet Center:** This research has made use of data and/or services provided by the International Astronomical Union's Minor Planet Center.
