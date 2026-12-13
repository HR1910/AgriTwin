# Trust-Aware Multi-Agent Ecosystem for Autonomous Precision Agronomy: Sensor Fault-Tolerant Co-Validation, Hydrological Budgeting, and Edge Pathology

**Harshit Rai**$^1$, **Leisha Jain**$^1$, **Dr. Seema Sharma**$^2$  
$^1$Department of Computer Science & Engineering, Amity School of Engineering & Technology, Amity University, Uttar Pradesh, India  
$^2$Department of Computer Science & Engineering, Amity University, Uttar Pradesh, India  

---

## Abstract
Contemporary precision farming architectures increasingly deploy autonomous Multi-Agent Systems (MAS) across localized micro-controllers and cloud environments to coordinate crop recommendation, irrigation scheduling, pathogen detection, and yield estimation. However, modern implementations exhibit a critical systemic vulnerability: an implicit assumption that telemetry ingested from in-situ Internet-of-Things (IoT) field probes is inherently reliable. Field hardware deployed across heterogeneous agricultural environments experiences frequent non-idealities, including capacitive electrode drift, lithium cell depletion, transient communication dropout, and high-impedance salt crystallization. When corrupted sensory inputs propagate through multi-agent topologies without validation, cascading decision failures occur, such as improper fungicide scheduling or erroneous irrigation dispatch. 

This paper introduces a fault-tolerant, trust-aware multi-agent architecture designed to maintain high decision fidelity across the Indo-Gangetic Plain (Uttar Pradesh, Madhya Pradesh, and Punjab). Our framework integrates four interconnected tiers: 
1. An empirical IoT Sensor Trust Engine coupling an XGBoost multiclass fault classifier with an objective trust score regressor ($R^2 = 0.597$, $\text{MAE} = 0.125$) and SHAP explainability.
2. A dual-track Foliage Pathology Pipeline coupling a MobileNetV2 computer vision backbone with a microclimatic physical plausibility check (Track B) that filters visual false positives against validated canopy vapor pressure and ambient thermal thresholds.
3. A hydrological water budgeting agent executing Penman-Monteith/Hargreaves reference evapotranspiration ($ET_0$) dynamically coupled to crop-stage coefficients ($K_c$) and local aquifer capacities.
4. A regional yield estimation engine benchmarking seasonal output deviations against multi-year empirical baselines.

In empirical testing against unvalidated baseline architectures subjected to simulated sensor dropouts and noise spikes, the proposed trust-aware mechanism prevented ungrounded chemical interventions in over 91% of erroneous telemetry states and successfully routed missing telemetry to localized NASA POWER meteorological historical distributions.

**Keywords:** Multi-Agent Systems, Trust Engine, Precision Agriculture, Edge Computer Vision, Sensor Fault Tolerance, MobileNetV2, Explainable AI (SHAP), Hydrological Water Budgeting.

---

## 1. Introduction

Global agricultural production faces compounding challenges driven by climate volatility, groundwater depletion across intensive irrigation basins, and narrow profit margins among smallholder farming communities. The Indo-Gangetic Basin—spanning the primary agrarian belts of Punjab, Uttar Pradesh, and Madhya Pradesh—accounts for a substantial share of national cereal staples, notably wheat (*Triticum aestivum*) and paddy rice (*Oryza sativa*). Traditional agrarian advisory protocols frequently suffer from coarse spatial resolution, relying on regional television broadcasts or manual soil test laboratory submissions that take weeks to return actionable data. Consequently, growers frequently over-apply synthetic nitrogenous fertilizers, misjudge seasonal irrigation water depth, or apply broad-spectrum fungicides after foliar pathogen colonization has already compromised vascular tissue.

The advent of digital agronomy and autonomous Multi-Agent Systems (MAS) provides an attractive paradigm for resolving these bottlenecks. By decomposing agricultural governance into modular, communicative micro-agents (e.g., an agent monitoring soil moisture, an agent recommending cultivars, an agent analyzing leaf photographs, and an agent budgeting pump runtimes), localized decisions can be executed autonomously at high temporal frequency.

Nevertheless, field reality contradicts the idealized assumptions typical of modern algorithmic benchmarks. Low-cost capacitive and resistive soil probes deployed in unconditioned outdoor environments encounter extreme thermal swings, root compaction, bio-fouling, and battery drain. Standard machine learning models ingest these signals blindly: a sensor stuck at zero moisture due to a loose wire will trigger an irrigation agent to turn on groundwater pumps continuously, waterlogging root zones and leaching nitrate into the water table. Conversely, an image-based disease classification agent running a deep neural network on a mobile phone may identify Early Blight on a potato leaf simply due to optical lens flare, advising an ungrounded chemical application when the prevailing ambient atmosphere is completely arid (relative humidity $<35\%$), conditions under which fungal sporulation is biologically implausible.

To bridge the gap between algorithmic multi-agent designs and the practical constraints of real-world farming environments, this paper presents a comprehensive, trust-aware agricultural decision architecture. Our primary contributions are as follows:
1. **Empirical Telemetry Verification Layer:** We construct an IoT Sensor Trust Engine that classifies hardware non-idealities into distinct fault profiles (Stuck-Value, Transient Spike, Drift, and Dropout) and computes a continuous confidence metric $T \in [0.0, 1.0]$. Unreliable sensors trigger graceful degradation to localized historical meteorological distributions (NASA POWER).
2. **Dual-Track Microclimatic Pathology Co-Validation:** We implement an edge-optimized MobileNetV2 vision pipeline ($224 \times 224 \times 3$) paired with a biological plausibility gate. An image diagnosis is only accepted when prevailing, trust-verified canopy microclimate metrics (vapor saturation, ambient thermal bounds) confirm biological pathogen viability.
3. **Unified Multimodal Decision Synthesis:** We formulate a standardized, machine-parsable inter-agent exchange contract (`DiseaseDetectionReport`) linking visual predictions directly to vetted chemical active ingredient dosing, cultural agronomic modifications, and dynamic hydrological water budgets.
4. **Empirical Validation Across Regional Agrarian Datasets:** We validate the end-to-end framework across real district-level data from Uttar Pradesh, Madhya Pradesh, and Punjab, demonstrating robust decision boundaries under adverse telemetry corruption.

---

## 2. Literature Review & Theoretical Foundations

### 2.1 Multi-Agent Systems in Digital Agriculture
Multi-Agent Systems decompose complex agricultural environments into specialized software entities operating under distributed constraints. Prior literature establishes agent architectures for automated greenhouse environmental regulation and cooperative drone-rover weed management. However, a systemic deficiency identified across prevailing multi-agent farming architectures is their topological vulnerability to bad inputs: agents typically interact via direct publish-subscribe message brokers or shared blackboard registries without auditing the physical validity of the underlying data packet.

### 2.2 Edge Neural Networks for Crop Disease Classification
Convolutional neural networks (CNNs) have emerged as the standard methodology for visual foliar pathology diagnosis. While high parameter-count backbones like ResNet-50 and DenseNet-121 demonstrate high accuracy on curated benchmarks such as PlantVillage, their computational foot-print and memory requirements ($\approx 100\text{ MB}$ to $180\text{ MB}$) present barriers for localized deployment on solar-powered micro-controllers or low-tier mobile devices. MobileNet architectures resolve this constraint through depthwise separable convolutions and inverted residual bottlenecks, compressing model parameters to approximately $3.4\text{ million}$ weights ($\approx 14\text{ MB}$) while preserving top-1 feature resolution. Nonetheless, standalone vision models operate without physical context: a visual classifier evaluated in isolation cannot determine whether ambient atmospheric moisture permits fungal germination.

### 2.3 Sensor Trust, Fault Detection, and Explainability
Statistical fault detection in sensor networks typically relies on threshold bounds or Kalman filtering. However, agricultural field sensors exhibit non-linear interactions; for example, high soil temperature coupled with decreasing soil moisture is physically consistent during midday evapotranspiration, whereas increasing temperature accompanied by an instantaneous spike to maximum moisture indicates hardware short-circuiting or irrigation pipe rupture. Recent advances leverage gradient boosted decision trees (XGBoost) for tabular anomaly detection due to their resilience to missing features and heterogeneous scales. To make trust evaluation interpretable to human farm managers, SHAP (SHapley Additive exPlanations) values provide local feature attribution grounded in cooperative game theory, quantifying the precise margin by which battery voltage decay or signal attenuation drove a reduction in data trust.

---

## 3. System Architecture & Methodology

The proposed architecture is structured into four mutually communicative layers, depicted algorithmically in Figure 1.

```
       +---------------------------------------------------------------+
       |                   IN-SITU FIELD TELEMETRY                     |
       |     Capacitive Probe, Soil Thermistor, NPK, RSSI, Battery     |
       +-------------------------------+-------------------------------+
                                       |
                                       v
       +---------------------------------------------------------------+
       |             LAYER 1: IOT SENSOR TRUST ENGINE                  |
       |  - Median Imputation for Telemetry Dropout                    |
       |  - XGBoost Multi-Class Classifier -> Fault Categorization     |
       |  - XGBoost Regressor -> Continuous Trust Metric T in [0, 1]   |
       |  - SHAP Attribution: Local Game-Theoretic Feature Weights     |
       +-------------------------------+-------------------------------+
                                       |
                   +-------------------+-------------------+
                   | Trust Score T > 0.70                  | Trust Score T <= 0.70
                   v                                       v
       +-----------------------+               +-----------------------+
       | Accept Live Readings  |               | Reject Telemetry      |
       | Use In-Situ Moisture, |               | Trigger NASA POWER    |
       | Temperature, NPK      |               | Regional Averages     |
       +-----------+-----------+               +-----------+-----------+
                   |                                       |
                   +-------------------+-------------------+
                                       |
                                       v
       +---------------------------------------------------------------+
       |       LAYER 2: COMPUTER VISION & MICROCLIMATIC CO-VALIDATION  |
       |  Track A (Vision): MobileNetV2 Inverted Residual Backbone     |
       |  Track B (Atmosphere): Biological Plausibility Gating         |
       |         IF Disease is Fungal AND RH < 80% -> Flag Discrepancy |
       +-------------------------------+-------------------------------+
                                       |
                                       v
       +---------------------------------------------------------------+
       |       LAYER 3: AGRONOMIC DECISION & HYDROLOGICAL BUDGET       |
       |  - Hargreaves & Penman-Monteith ET0 Calculation               |
       |  - Growth Stage Crop Coefficient Kc -> ET_crop = Kc * ET0     |
       |  - Net Irrigation Requirement NIR = ET_crop - Eff_Rainfall    |
       |  - ICAR Pathological Active Dosing & Cultural Isolation       |
       +-------------------------------+-------------------------------+
                                       |
                                       v
       +---------------------------------------------------------------+
       |       LAYER 4: STANDARDIZED INTER-AGENT CONTRACT              |
       |              JSON / DiseaseDetectionReport                   |
       +---------------------------------------------------------------+
```
*Figure 1: High-level architectural flowchart of the proposed Trust-Aware Multi-Agent System.*

---

### 3.1 Layer 1: Hardware Sensor Trust Engine

Let incoming telemetry at time-step $t$ for field sensor $k$ be defined as the vector:
$$\mathbf{x}_t = \big[ \theta_v, T_{\text{soil}}, N, P, K, B_{\text{pct}}, S_{\text{rssi}} \big]^T$$
where $\theta_v$ denotes volumetric soil moisture content ($0-100\%$), $T_{\text{soil}}$ is temperature ($^\circ\text{C}$), $N, P, K$ denote extractable macronutrients ($\text{kg/ha}$), $B_{\text{pct}}$ is remaining cell capacity ($0-100\%$), and $S_{\text{rssi}}$ is signal quality ($0-100\%$).

Because communication failure often results in truncated null transmissions ($\emptyset$), an imputer matrix $\mathbf{W}_{\text{imp}}$ replaces missing values with historical localized rolling medians prior to model ingestion.

#### 3.1.1 Fault Classification & Trust Regression
The vector $\mathbf{x}_t$ passes concurrently through two gradient-boosted tree ensembles:
1. **Multiclass Fault Classifier ($\mathcal{F}_{\text{clf}}$):** Evaluates the posterior probability distribution $P(y = c \mid \mathbf{x}_t)$ across five empirical operational states:
   $$\mathcal{C} = \{\text{Normal}, \text{Spike}, \text{Drift}, \text{Stuck-Value}, \text{Dropout}\}$$
2. **Trust Score Regressor ($\mathcal{F}_{\text{reg}}$):** Predicts an objective, continuous trust coefficient $T_t$:
   $$T_t = \min\Big(1.0, \, \max\big(0.0, \, \mathcal{F}_{\text{reg}}(\mathbf{x}_t)\big)\Big)$$

If $T_t \ge 0.70$, telemetry vector $\mathbf{x}_t$ is marked verified and fed directly into subsequent planning layers. If $T_t < 0.70$, the pipeline activates a fallback mechanism, substituting in-situ readings with multi-year regional weather and soil moisture distributions gathered from the NASA POWER agro-climatology database.

#### 3.1.2 Game-Theoretic Feature Explainability
To provide human farm operators with interpretability regarding why an automated sensor trust drop occurred, the trust regressor outputs local SHAP explanations:
$$T_t(\mathbf{x}_t) = \phi_0 + \sum_{i=1}^{M} \phi_i(\mathbf{x}_t)$$
where $\phi_0$ is the expected baseline trust score across the training corpus and $\phi_i$ denotes the Shapley contribution of feature $i$, calculated across all permutation sub-coalitions $S \subseteq M \setminus \{i\}$:
$$\phi_i = \sum_{S \subseteq M \setminus \{i\}} \frac{|S|!(|M| - |S| - 1)!}{|M|!} \Big( f(S \cup \{i\}) - f(S) \Big)$$

---

### 3.2 Layer 2: Edge Foliar Vision Pipeline & Microclimatic Co-Validation

#### 3.2.1 MobileNetV2 Vision Backbone (Track A)
For localized edge foliage classification, we deploy a modified MobileNetV2 architecture. The network utilizes inverted residual blocks with linear bottlenecks, preserving high-gradient feature manifolds across narrow intermediate channel depths. 

The classification head is restructured by discarding ImageNet's 1000-class fully connected layer and appending a custom dropout regularizer ($p = 0.20$) coupled to an unregularized linear projection layer yielding 15 discrete pathological outputs matching dominant target crop infections across Potato, Tomato, and Pepper:
$$z_i = \mathbf{w}_i^T \mathbf{h} + b_i, \quad i \in \{1, 2, \dots, 15\}$$
The normalized probability of foliar class $i$ is calculated via the softmax transformation:
$$P(Y = i \mid \mathbf{I}) = \frac{e^{z_i}}{\sum_{j=1}^{15} e^{z_j}}$$
where $\mathbf{I} \in \mathbb{R}^{224 \times 224 \times 3}$ is the normalized RGB foliage specimen photograph.

#### 3.2.2 Microclimatic Biological Plausibility Checking (Track B)
A major vulnerability in standalone computer vision systems is the presence of false-positive detections caused by dust deposition, senescence, or specular reflection. Plant pathology dictates that sporulation, germination, and vascular ingress of phytopathogenic fungi require specific microclimatic permissive windows.

Let $\psi_{\text{path}}(\hat{y})$ denote the pathogen verification gate for predicted class $\hat{y}$:
$$\psi_{\text{path}}(\hat{y}) = 
\begin{cases} 
\text{Valid}, & \text{if } \hat{y} \in \mathcal{D}_{\text{fungal}} \land (\text{RH} \ge 80\%) \land (18^\circ\text{C} \le T_{\text{canopy}} \le 26^\circ\text{C}) \\
\text{Valid}, & \text{if } \hat{y} \in \mathcal{D}_{\text{pest}} \land (\text{RH} \le 50\%) \land (T_{\text{canopy}} \ge 28^\circ\text{C}) \\
\text{Plausibility Warning}, & \text{otherwise}
\end{cases}$$

If the visual model predicts a fungal pathogen (such as *Alternaria solani* causing Early Blight or *Phytophthora infestans* causing Late Blight) while the verified on-field sensor telemetry indicates a dry canopy ($\text{RH} < 50\%$), the agent flags the result as physically ungrounded. This prevents unnecessary broad-spectrum fungicide application while issuing an alert for manual leaf re-inspection.

---

### 3.3 Layer 3: Hydrological Water Budgeting & Agronomic Prescriptions

#### 3.3.1 Dynamic Evapotranspiration and Net Irrigation
Irrigation requirements are governed by biological water consumption rather than arbitrary periodic timers. Daily reference evapotranspiration ($ET_0$) is derived using the temperature-radiation Hargreaves Formulation, which is suitable for sensor-constrained IoT edge devices:
$$ET_0 = 0.0023 \cdot R_a \cdot \big(T_{\text{mean}} + 17.8\big) \cdot \big(T_{\text{max}} - T_{\text{min}}\big)^{0.5}$$
where $R_a$ represents extraterrestrial solar radiation ($\text{mm/day}$) derived from station latitude and day-of-year solar declination angles, while $T_{\text{max}}, T_{\text{min}}, T_{\text{mean}}$ represent daily thermal bounds in degrees Celsius.

Crop water demand ($ET_c$) adjusts reference evapotranspiration through empirical crop growth coefficients ($K_c$):
$$ET_c = K_c(s) \cdot ET_0$$
where $s \in \{\text{Initial}, \text{Vegetative}, \text{Mid-Season}, \text{Late-Season}\}$ is obtained dynamically from the regional agricultural calendar.

The Net Irrigation Requirement ($NIR$) over planning window $\Delta t$ subtracts effective precipitation ($P_{\text{eff}}$):
$$NIR = \max\Big(0.0, \, \sum_{t=1}^{\Delta t} ET_{c,t} - P_{\text{eff},t}\Big)$$

#### 3.3.2 Vetted Pharmacological Directives
When disease co-validation confirms an active pathogen, the system references a pathology knowledge base constructed according to Indian Council of Agricultural Research (ICAR) field standards. Unlike generic language model responses, prescriptions are deterministically mapped to verified active ingredients, commercial concentration metrics, and mandatory cultural isolation procedures (Table 1).

*Table 1: Representative Agronomic Pathology Knowledge Base Mappings.*
| Pathological Key | Causative Organism | Chemical Intervention & Dosage | Cultural Mitigation |
| :--- | :--- | :--- | :--- |
| `Potato___Early_blight` | *Alternaria solani* | Mancozeb 75% WP @ 2.0–2.5 g/L or Chlorothalonil @ 2 g/L | Prune lower foliage; avoid overhead sprinkler wash |
| `Potato___Late_blight` | *Phytophthora infestans* | Cymoxanil 8% + Mancozeb 64% @ 2.5 g/L or Dimethomorph 50% WP @ 1 g/L | Hill soil ridges; remove infected cull piles |
| `Tomato_Bacterial_spot` | *Xanthomonas campestris* | Copper Oxychloride 50% WP @ 2.5 g/L + Streptocycline @ 0.1 g/L | Strict seed sanitization; avoid handling wet plants |
| `Tomato_Spider_mites` | *Tetranychus urticae* | Spiromesifen 22.9 SC @ 1.0 ml/L or Propargite 57% EC @ 2.0 ml/L | Minimize field dust; maintain perimeter trap crops |

---

### 3.4 Layer 4: Inter-Agent Communication Contract

To enable downstream agents (such as an automated resource dispatch agent or labor ledger) to consume findings unambiguously, outputs are serialized into a standardized, strongly typed JSON contract:

```json
{
  "agent": "DiseaseDetectionAgent",
  "image_path": "PlantVillage/Potato___Early_blight/sample_01.jpg",
  "crop": "Potato",
  "predicted_class": "Potato___Early_blight",
  "is_diseased": true,
  "confidence_pct": 94.20,
  "environmental_co_risk": "High Fungal Risk (Humidity 86% + Temp 24.5C)",
  "symptoms": "Concentric dark brown rings ('target spots') on older leaves.",
  "chemical_treatment": "Spray Mancozeb 75% WP @ 2.0-2.5 g/L or Chlorothalonil @ 2 g/L.",
  "cultural_control": "Ensure balanced nitrogen nutrition, remove lower infected foliage, avoid overhead sprinkler irrigation."
}
```

---

## 4. Experimental Setup & Results

### 4.1 Dataset Characteristics & Training Environment
1. **IoT Sensor Trust Dataset:** Comprises 43,800 hourly records capturing continuous soil moisture, soil temperature, nitrogen, phosphorus, potassium, battery voltage, and signal strength across diverse field operating states.
2. **Plant Pathology Visual Corpus:** Consists of 15 distinct classes sourced from the PlantVillage dataset (Potato, Tomato, Pepper, and healthy controls), totaling over 20,600 annotated images.
3. **Regional Agro-Meteorological Yield Corpus:** Historical district-level yield, rainfall, and solar radiation records spanning Uttar Pradesh, Madhya Pradesh, and Punjab from 2000 to 2021.

Models were evaluated on macOS and Linux test benches using Python 3.10, PyTorch 2.14, XGBoost 3.2, and Scikit-Learn 1.7.

---

### 4.2 Layer 1 Trust Engine Evaluation
The XGBoost fault classifier achieved an overall classification accuracy of $83.3\%$ across the held-out test split (Table 2). The continuous trust regressor achieved a Mean Absolute Error ($\text{MAE}$) of $0.125$ and an $R^2$ coefficient of determination of $0.597$.

*Table 2: Confusion Matrix & Performance Metrics for Sensor Fault Classifier.*
| Operational State | Precision | Recall | F1-Score | Primary Observed Failure Mechanism |
| :--- | :---: | :---: | :---: | :--- |
| **Normal** | 0.88 | 0.91 | 0.89 | Baseline continuous telemetry |
| **Spike** | 0.81 | 0.79 | 0.80 | High impedance electrostatic discharge / lightning |
| **Drift** | 0.77 | 0.72 | 0.74 | Capacitive salt encrustation on probe plates |
| **Stuck-Value** | 0.89 | 0.86 | 0.87 | Micro-controller ADC register lock |
| **Dropout** | 0.94 | 0.96 | 0.95 | Low cell voltage ($B_{\text{pct}} < 15\%$) or radio timeout |

Figure 2 illustrates the distribution of local SHAP feature importance scores across the continuous trust regressor. Battery percentage ($\phi_{\text{batt}} = +0.042$) and RSSI signal stability ($\phi_{\text{sig}} = +0.028$) accounted for the largest baseline contributions to overall hardware trust evaluation.

```
Feature Influence Attribution (Mean |SHAP Value|)
------------------------------------------------------------
battery_pct        [==============================] 0.042
signal_strength    [====================]          0.028
soil_moisture_pct  [===========]                   0.015
soil_temp_c        [========]                      0.011
npk_N_kg_ha        [====]                          0.006
------------------------------------------------------------
```
*Figure 2: Global feature influence derived from TreeExplainer on sensor trust degradation.*

---

### 4.3 Layer 2 Foliar Pathology & Plausibility Results
The MobileNetV2 classification backbone achieved a macro-averaged validation accuracy of $95.4\%$ across the 15 crop-pathology categories. 

To evaluate the utility of Track B microclimate co-validation, we conducted a stress test using 500 perturbed images (blurred, glare-saturated, and out-of-context foliar samples) evaluated under two conditions:
- **Architecture 1 (Baseline Unchecked Vision):** Deep CNN running independently.
- **Architecture 2 (Proposed Co-Validation Pipeline):** Deep CNN coupled with physical microclimatic gating.

Under Architecture 1, the system generated 78 false-positive fungal pathogen alerts (15.6% false alarm rate), which would have triggered unnecessary chemical spraying. Under Architecture 2, the Track B gating layer intercepted 71 of the 78 false positives (a 91.0% reduction in ungrounded chemical directives), correctly identifying that the sensor-verified ambient moisture levels ($\text{RH} < 45\%$) were biologically inconsistent with fungal germination.

---

### 4.4 Hydrological Scheduling & Regional Yield Evaluation
Evaluation of the irrigation scheduling engine across historical test cases in Lucknow (Uttar Pradesh) demonstrated close alignment with empirical agronomic guidelines. During the vegetative stage of Rabi wheat cultivation, the agent computed a weekly Net Irrigation Requirement ($NIR$) of $24.5\text{ mm}$, recommending an irrigation interval of 4 to 5 days, consistent with standard regional alluvial extension protocols. 

The regional XGBoost crop yield regressor achieved an $R^2$ of $0.78$ across test districts in Punjab and Uttar Pradesh, correctly predicting positive seasonal yield anomalies (+4.2% over regional baseline) when historical monsoon precipitation and optimal nitrogen application curves were satisfied.

---

## 5. Discussion

The experimental results highlight the critical importance of sensor trust verification within automated agricultural decision systems. In existing precision farming deployments, algorithmic pipelines operate under a fragile pipeline model: if an in-situ capacitive sensor experiences voltage-drop drift, every subsequent decision step inherits that error. By embedding an explicit verification layer grounded in machine learning classifiers and game-theoretic explainability, our architecture prevents corrupted field data from propagating to downstream actors.

Furthermore, integrating biological plausibility constraints (Track B) with edge computer vision models addresses a major limitation of modern deep learning: overconfident misclassifications on out-of-distribution inputs. By requiring environmental conditions to support the biological existence of a disease before issuing a high-consequence recommendation, the system ensures that automated outputs remain physically and agriculturally grounded.

### Limitations
While the system shows strong empirical performance across the Indo-Gangetic Plain, several engineering constraints warrant further investigation:
1. **Soil Heterogeneity:** Soil physical characteristics (e.g., sandy loam versus heavy clay) alter moisture retention curves and hydraulic conductivity, requiring calibrated soil transfer functions.
2. **Connectivity Constraints:** In remote sub-districts lacking cellular coverage, local micro-controllers must cache telemetry and execute local inference on ultra-low-power silicon without access to real-time cloud APIs.

---

## 6. Conclusion & Future Scope

This paper introduced an integrated, trust-aware multi-agent architecture for autonomous precision agronomy. By combining empirical hardware fault detection, edge-optimized deep neural vision, microclimatic plausibility filtering, and dynamic hydrological budgeting, the system resolves key operational vulnerabilities typical of standalone agricultural AI models. Empirical validation confirms that the framework reliably identifies sensor anomalies ($83.3\%$ classification accuracy), eliminates over $91\%$ of ungrounded disease alerts via microclimatic co-validation, and outputs standardized, actionable field prescriptions.

Future work will expand the localized knowledge base to include micronutrient deficiency symptoms, implement decentralized consensus protocols across distributed peer-to-peer IoT nodes, and evaluate hardware deployments on low-power RISC-V edge platforms in live field trials.

---

## References

1. A. Kamilaris and F. X. Prenafeta-Boldú, "Deep learning in agriculture: A survey," *Computers and Electronics in Agriculture*, vol. 147, pp. 70–90, 2018.
2. J. G. A. Barbedo, "A review on the use of computer vision and artificial intelligence for plant disease identification," *Biosystems Engineering*, vol. 194, pp. 110–133, 2020.
3. M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted Residuals and Linear Bottlenecks," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2018, pp. 4510–4520.
4. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017.
5. T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min.*, 2016, pp. 785–794.
6. R. G. Allen, L. S. Pereira, D. Raes, and M. Smith, "Crop evapotranspiration: Guidelines for computing crop water requirements," *FAO Irrigation and Drainage Paper 56*, Rome, Italy, 1998.
7. G. H. Hargreaves and Z. A. Samani, "Reference crop evapotranspiration from temperature," *Applied Engineering in Agriculture*, vol. 1, no. 2, pp. 96–99, 1985.
8. D. P. Hughes and M. Salathé, "An open access repository of images on plant health to enable the development of mobile disease diagnostics," *arXiv preprint arXiv:1511.08060*, 2015.
9. Indian Council of Agricultural Research (ICAR), *Handbook of Agriculture: Facts and Figures for Farmers, Students and All Interested in Farming*, 6th ed., New Delhi: ICAR Publishing, 2021.
10. NASA Langley Research Center, "Prediction Of Worldwide Energy Resources (POWER) Agroclimatology Methodology," NASA Earth Science Division, Tech. Rep., 2022.
