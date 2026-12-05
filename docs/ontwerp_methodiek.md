# RF-Ontwerpmethodiek, 3D FDTD-formalisme & Fysische Validatie

Dit document beschrijft de elektromagnetische ontwerppijplijn achter beide multi-GHz PCB trace-antennes: van analytisch voorontwerp en niet-uniforme 3D FDTD-simulatie tot iteratieve optimalisatie en fabricagetolerantie-analyse.

---

## 1. Waarom analytische formules alleen tekortschieten boven 2 GHz

Voor een eerste schatting van kopergeometrieën zijn transmissielijn- en trilholtemodellen onmisbaar, maar in het multi-GHz-gebied treden effecten op die in gesloten formules niet nauwkeurig te vangen zijn:

1. **Eindig massavlak & retourstromen (IFA op 2,45 GHz):** bij een Planar Inverted-F Antenna fungeert het PCB-massavlak als de "tweede helft" van de straler. De exacte lengte en breedte van het massavlak (hier $50 \times 21\text{ mm}$) verschuiven zowel de resonantiefrequentie als de stralingsweerstand met tientallen MHz en tientallen Ohms.
2. **Randvelden en inset-sleufkoppeling (Patch Array op 5,80 GHz):** de klassieke Balanis-benadering ($\cos^2(\pi y_0/L)$) verwaarloost de magnetische/capacitieve verstoring van de $0{,}60\text{ mm}$ brede inset-sleuf én de parasitaire reactantie van de symmetrische $50\,\Omega \to 100\,\Omega$ T-splitsing en de 90°-bochten.
3. **Diëlektrische dispersie en verliezen ($\tan\delta$):** standaard FR-4 heeft $\tan\delta \approx 0{,}020$ rond 2–6 GHz. Bij een hoog-Q resonerende microstrip-patch zorgt dit voor aanzienlijke diëlektrische absorptie, een lagere stralingsefficiëntie én een merkbaar bredere $-10\text{ dB}$-bandbreedte dan een verliesvrij model voorspelt.

In dit project wordt daarom een gesloten lus gebruikt:

$$\text{Analytisch voorontwerp} \longrightarrow \text{3D FDTD Maxwell-solver} \longrightarrow \text{Nelder-Mead optimalisatie} \longrightarrow \text{Fijn-grid NTFF + }\varepsilon_r\text{-tolerantie} \longrightarrow \text{KiCad / Gerber / Touchstone}$$

---

## 2. Analytische basismodellen (`sim/rf_analytics.py`)

### 2.1 Microstrip-transmissielijnen (Hammerstad-Jensen + Kirschning-Jansen)
Voor de $50\,\Omega$-stam en $100\,\Omega$-voedingstakken van de 5,80 GHz patch-array berekenen we de karakteristieke impedantie $Z_0(f)$ en effectieve permittiviteit $\varepsilon_{\text{eff}}(f)$ met de quasi-statische Hammerstad-Jensen-vergelijkingen (1980), aangevuld met Kirschning-Jansen frequentiedispersie (1982).

### 2.2 Coplanar Waveguide with Ground — CPWG (Wadell / Simons)
Voor de 2,45 GHz IFA gebruiken we een **50 Ω CPWG** op 1,6 mm FR-4 ($W = 1{,}79\text{ mm}$, sleuf $g = 0{,}35\text{ mm}$). Een gewone 50 Ω microstrip op 1,6 mm FR-4 zou immers ~3,0 mm breed worden — onpraktisch breed voor 0402-matchingcomponenten en SMA-aansluitingen. De conforme afbeelding met volledige elliptische integralen van de eerste soort $K(k)/K'(k)$ levert:

$$\varepsilon_{\text{eff}} = \frac{1 + \varepsilon_r \frac{K(k_1)/K'(k_1)}{K(k_0)/K'(k_0)}}{1 + \frac{K(k_1)/K'(k_1)}{K(k_0)/K'(k_0)}}, \qquad Z_0 = \frac{60\pi}{\sqrt{\varepsilon_{\text{eff}}}\left(\frac{K(k_0)}{K'(k_0)} + \frac{K(k_1)}{K'(k_1)}\right)}$$

Langs beide zijden van het CPWG-kanaal is een dichte **via-stitching fence** geplaatst (steek $\approx 2{,}0\text{ mm} \ll \lambda_g/10$) om parasitaire parallel-plate- en slotline-modi te onderdrukken.

### 2.3 Optimale 90°-bochtafschuining (Douville & James)
Een haakse 90°-microstripbocht introduceert overtollige shuntcapaciteit bij 5,8 GHz. In de uiteindelijke PCB-layout (KiCad & Gerbers) worden de buitenhoeken van beide $100\,\Omega$-bochten afgeschuind volgens de empirische formule van Douville & James (1978):

$$M = 52 + 65\,e^{-1{,}35\,W/h}\;[\%]$$

---

## 3. De 3D Graded-Mesh FDTD Maxwell-solver (`sim/fdtd_solver.cpp`)

De volledige driedimensionale golfvergelijkingen van Maxwell worden direct in het tijddomein opgelost in C++17 met OpenMP-parallellisatie:

$$\nabla \times \vec{H} = \varepsilon \frac{\partial \vec{E}}{\partial t} + \sigma \vec{E} + \vec{J}_s, \qquad \nabla \times \vec{E} = -\mu_0 \frac{\partial \vec{H}}{\partial t}$$

Belangrijkste numerieke kenmerken:

| Onderdeel | Implementatie | Fysische reden |
| :--- | :--- | :--- |
| **Niet-uniform Yee-rooster** | Exacte knooppunt-snapping op elke koper- en substraatrand (`build_graded_axis`), met geleidelijke expansie ($\le 1{,}28\times$) naar de luchtmantel | Elimineert trapfouten (*staircasing*) op sub-millimeter sleuven ($0{,}35\text{ mm}$) en dunne substraten ($0{,}508\text{ mm}$) |
| **Randvoorwaarden** | 8-laags **CPML** (*Convolutional Perfectly Matched Layer*, Roden & Gedney 2000) aan alle 6 zijden | Absorbeert zowel lopende als evanescente golven ($< -60\text{ dB}$ reflectie) voor vrije-ruimte straling |
| **Diëlektrisch verlies** | Effectieve geleiding $\sigma_d = 2\pi f_0 \varepsilon_0 \varepsilon_r \tan\delta$ met oppervlakte-gewogen middeling over de 4 aanliggende Yee-cellen | Tweede-orde nauwkeurigheid op het FR-4/lucht-grensvlak en realistische $\eta_{\text{rad}}$ |
| **50 Ω Lumped Port** | Semi-impliciete resistieve spanningsbron ($R_s = 50\,\Omega$) met breedbandige Gaussische puls; $I(t)$ via exacte Ampère-lus $\oint \vec{H}\cdot d\vec{l}$ en halve-tijdstap fasecorrectie $e^{-j\omega\Delta t/2}$ | Unconditioneel stabiel; levert exacte breedbandige $Z_{\text{in}}(f)$, $S_{11}(f)$ en VSWR in één tijddomein-run |
| **Verre-veld (NTFF)** | On-the-fly DFT op een gesloten 6-zijdig **Huygens-oppervlak** ($\vec{J}_s = \hat{n}\times\tilde{\vec{H}}$, $\vec{M}_s = -\hat{n}\times\tilde{\vec{E}}$) | Berekent directe 3D directiviteit $D(\theta,\phi)$, Poynting-flux $P_{\text{rad}}$, stralingsefficiëntie $\eta_{\text{rad}} = P_{\text{rad}}/P_{\text{acc}}$ en gerealiseerde gain |

---

## 4. Fysische validatie tegen analytische referentiemodellen

Voordat de PCB-antennes worden ontworpen, verifieert `sim/run_validation.py` de solver op twee onafhankelijke tekstboekproblemen:

![Fysische validatie van de 3D FDTD-solver](images/solver_validatie.png)

1. **Halvegolf-dipool in vrije ruimte ($L = 47{,}0\text{ mm}$, $f_0 \approx 3{,}0\text{ GHz}$):**
   - **Ingangsimpedantie bij resonantie:** $R_{\text{in}} = 72{,}72\,\Omega$ (analytische theorie dunne $\lambda/2$-dipool: $73{,}1\,\Omega$, afwijking $0{,}5\%$).
   - **Energiebehoud:** stralingsefficiëntie $\eta_{\text{rad}} = 99{,}33\%$ en verhouding verre-veld/nabij-veld vermogen $P_{\text{ver}}/P_{\text{nabij}} = 1{,}0006$ ($0{,}06\%$ consistentie).
   - **Directiviteit:** $D_{\max} = 2{,}16\text{ dBi}$ (theorie: $2{,}15\text{ dBi}$), waarbij het volledige E-vlak patroon exact samenvalt met de Balanis-formule.
2. **Oneindig lange 50 Ω microstriplijn op 0,80 mm FR-4 ($W = 1{,}52\text{ mm}$, afgesloten in CPML):**
   - Gemiddelde FDTD-impedantie over 1,5–7,0 GHz: $48{,}80\,\Omega$ tegen $50{,}15\,\Omega$ volgens Hammerstad-Jensen (max. afwijking $1{,}90\,\Omega$, reflectie $|S_{11}| < -36{,}1\text{ dB}$).
