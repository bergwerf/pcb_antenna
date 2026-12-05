# Fabricagespecificatie & BOM — 2,45 GHz PCB IFA Antenne

## 1. PCB-stackup (2-laags standaard FR-4)
| Parameter | Specificatie |
| :--- | :--- |
| **Afmetingen** | 50.0 × 32.0 mm |
| **Aantal lagen** | 2 (F.Cu, B.Cu) |
| **Kernmateriaal** | Standaard FR-4 (Tg ≥ 135 °C), $h = 1.60\text{ mm}$ |
| **Diëlektrische constante** | $\varepsilon_r = 4.40 \pm 5\%$ @ 2,45 GHz, $\tan\delta \approx 0.020$ |
| **Koperdikte** | 1 oz (35 µm) op F.Cu en B.Cu |
| **Oppervlaktebehandeling** | **ENIG (goud)** aanbevolen (vlak, lage skin-effect-verliezen, beschermt koper in soldeermasker-keepout) |
| **Soldeermasker** | Groen/matzwart; **keepout-venster op `F.Mask` boven de antennestraler** tegen $\varepsilon_r$-detuning |
| **Minimale spoor / spatie** | 0.35 mm (CPWG-sleuf) — ruim binnen standaard 0,15 mm fab-regels |
| **Via's** | 59× GND stitching via's (boor Ø0,30 mm, pad Ø0,60 mm) |

## 2. Geoptimaliseerde RF-geometrie (3D FDTD)
| Parameter | Waarde |
| :--- | :--- |
| Stralende arm $L_{\text{arm}}$ | **22.30 mm** |
| Voedingsaftakking $D_{\text{tap}}$ | **5.10 mm** |
| Armhoogte $H_{\text{arm}}$ | **5.56 mm** |
| Spoorbreedte IFA $W_{\text{trace}}$ | 1.60 mm |
| 50 Ω CPWG breedte / sleuf | 1.79 mm / 0.35 mm |
| Gesimuleerde resonantie $f_0$ | **2.435 GHz** ($|S_{11}| = -25.0\text{ dB}$) |
| -10 dB Bandbreedte | **310 MHz** (volledige 2,40–2,485 GHz ISM-band, slechtste $|S_{11}| = -18.8\text{ dB}$) |
| Gerealiseerde Gain / Efficiëntie | **2.16 dBi** / **89.6%** |

## 3. Stuklijst (BOM)
| Ref | Aantal | Waarde / Type | Behuizing | Opmerking |
| :--- | :---: | :--- | :--- | :--- |
| `J1` | 1 | 50 Ω SMA Edge-Launch (1,6 mm PCB) | Edge-Mount | Amphenol 132289 of Molex 73251-1150 |
| `L1` | 1 | 0 Ω RF-jumper (standaard) | 0402 | Vervangen door spoel/C bij VNA-finetuning |
| `C1, C2` | 2 | DNP (niet bestukt) | 0402 | Shunt-pads voor $\pi$-aanpassingsnetwerk |

## 4. Productiebestanden
- KiCad-project: `ifa_2g45_fr4.kicad_pro`, `ifa_2g45_fr4.kicad_pcb`
- Gerber + Excellon ZIP: `gerbers/ifa_2g45_fr4_gerbers.zip`
