# Fabricagespecificatie & BOM — 5,80 GHz 2×1 Microstrip Patch Array

## 1. PCB-stackup (2-laags 0,80 mm FR-4)
| Parameter | Specificatie |
| :--- | :--- |
| **Afmetingen** | 66.0 × 42.0 mm |
| **Aantal lagen** | 2 (F.Cu: patches + voedingsnetwerk, B.Cu: doorlopend massavlak) |
| **Kernmateriaal** | Standaard FR-4, **$h = 0.80\text{ mm}$** (kies bewust 0,8 mm i.p.v. 1,6 mm voor lage oppervlaktegolf-verliezen en slanke 50 Ω / 100 Ω lijnen) |
| **Diëlektrische constante** | $\varepsilon_r = 4.35 \pm 5\%$ @ 5,8 GHz, $\tan\delta \approx 0.020$ |
| **Koperdikte** | 1 oz (35 µm) op F.Cu en B.Cu |
| **Oppervlaktebehandeling** | **ENIG (goud)** sterk aanbevolen bij 5,8 GHz (huidiepte $\delta_s \approx 0{,}86\,\mu\text{m}$) |
| **Soldeermasker** | **Keepout-venster op `F.Mask` over beide patches en inset-sleuven** (voorkomt ~120 MHz verschuiving door masker-$\varepsilon_r$) |
| **Minimale spoor / spatie** | 0.35 mm (100 Ω tak) / 0.60 mm (inset-sleuf) |
| **Via's** | 12× GND launch-via's (boor Ø0,30 mm, pad Ø0,55 mm) bij SMA-voeding |

## 2. Geoptimaliseerde RF-geometrie & Prestaties (3D FDTD)
| Parameter | 0,80 mm FR-4 (dit PCB) | Referentie: 0,508 mm Rogers RO4350B |
| :--- | :---: | :---: |
| Patchbreedte × lengte ($W \times L$) | **15.80 × 11.66 mm** | 17.27 × 13.25 mm |
| Inset-diepte $y_0$ / sleuf $g$ | **1.84 mm** / 0.60 mm | 2.32 mm / 0.60 mm |
| Elementafstand $S$ | 31.0 mm ($0{,}60\,\lambda_0$) | 31.0 mm ($0{,}60\,\lambda_0$) |
| 50 Ω stam / 100 Ω takbreedte | 1.52 mm / 0.35 mm | 1.15 mm / 0.29 mm |
| Douville-James bochtafschuining | 88% | 82% |
| Resonantie $f_0$ / $|S_{11}|$ @ 5,80 GHz | **5.810 GHz** / **-24.1 dB** | 5.805 GHz / -24.6 dB |
| -10 dB Bandbreedte | **180 MHz** | 135 MHz |
| Directiviteit $D_{\max}$ | **9.51 dBi** | 9.86 dBi |
| Stralingsefficiëntie $\eta_{\text{rad}}$ | **47.7%** | **58.8%** |
| Gerealiseerde Gain $G_{\text{real}}$ | **6.28 dBi** | **7.54 dBi** |
| Bundelbreedte HPBW (H / E-vlak) | **50° / 90°** | 50° (H-vlak) |

## 3. Stuklijst (BOM)
| Ref | Aantal | Waarde / Type | Behuizing | Opmerking |
| :--- | :---: | :--- | :--- | :--- |
| `J1` | 1 | 50 Ω SMA Edge-Launch (0,8 mm PCB) | Edge-Mount | Amphenol 901-10511-2 of Cinch 142-0701-881 |

## 4. Productiebestanden
- KiCad-project: `patch_array_5g8_fr4.kicad_pro`, `patch_array_5g8_fr4.kicad_pcb`
- Gerber + Excellon ZIP: `gerbers/patch_array_5g8_fr4_gerbers.zip`
