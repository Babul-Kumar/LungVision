import { DiseaseName } from '@/types/xray';

export interface DiseaseExplanationEntry {
  explanation_key: string;
  canonical_name: DiseaseName | string;
  patient_friendly_name: string;
  terminology?: string | null;
  short_explanation: string;
  what_it_means: string;
  why_it_matters: string;
  ai_screening_interpretation: string;
  important_limitations: string;
  radiographic_signs: string[];
  review_status: 'MEDICALLY_REVIEWED' | 'REVIEW_REQUIRED' | string;
}

export const CATALOG_VERSION = '3.1.2-reviewed';

export const DISEASE_EXPLANATION_CATALOG: Record<DiseaseName, DiseaseExplanationEntry> = {
  Cardiomegaly: {
    explanation_key: 'cardiomegaly',
    canonical_name: 'Cardiomegaly',
    patient_friendly_name: 'Enlarged Heart Silhouette',
    terminology: 'Cardiac silhouette enlargement (cardiothoracic ratio > 0.50 on standard PA view)',
    short_explanation:
      'An enlarged appearance of the heart silhouette was flagged above the screening threshold.',
    what_it_means:
      'Cardiomegaly refers to an enlarged appearance of the heart on a chest X-ray.',
    why_it_matters:
      'It can be associated with several cardiac conditions, although projection and imaging technique can affect the apparent heart size.',
    ai_screening_interpretation:
      'The eligible model outputs crossed their configured screening thresholds. This reflects pattern similarity to training radiographs labeled for heart enlargement rather than a confirmed anatomical measurement or diagnosis.',
    important_limitations:
      'Anteroposterior (AP) portable projection, supine positioning, shallow inspiration, or magnification effects can make the heart shadow appear larger without true enlargement. Plain chest radiography cannot replace echocardiography or clinical evaluation.',
    radiographic_signs: [
      'Cardiothoracic ratio greater than 50% on an upright PA chest radiograph',
      'Left heart border extending toward the lateral chest wall',
      'Rounded or inferiorly displaced cardiac apex',
    ],
    review_status: 'MEDICALLY_REVIEWED',
  },
  Edema: {
    explanation_key: 'edema',
    canonical_name: 'Edema',
    patient_friendly_name: 'Fluid in Lungs / Pulmonary Congestion',
    terminology: 'Pulmonary interstitial or alveolar edema',
    short_explanation:
      'Patterns associated with excess fluid or vascular congestion in the lungs were flagged.',
    what_it_means:
      'Pulmonary edema refers to increased fluid within the lung air spaces or surrounding interstitial tissue, which can appear as hazy or diffuse markings on a chest X-ray.',
    why_it_matters:
      'Fluid in the lungs can be associated with heart strain, fluid overload, or other pulmonary conditions and warrants prompt clinician correlation.',
    ai_screening_interpretation:
      'The eligible model outputs crossed their configured screening thresholds. This reflects visual similarity to radiographs labeled with pulmonary edema and does not determine the underlying cause.',
    important_limitations:
      'Mild pulmonary congestion can overlap visually with chronic interstitial lung markings, atypical infection, or positional vascular fullness on a single 2D view.',
    radiographic_signs: [
      'Bilateral perihilar hazy opacities with indistinct vessel margins',
      'Kerley B lines along the peripheral lung bases',
      'Peribronchial cuffing and prominent upper lobe pulmonary vessels',
    ],
    review_status: 'MEDICALLY_REVIEWED',
  },
  Consolidation: {
    explanation_key: 'consolidation',
    canonical_name: 'Consolidation',
    patient_friendly_name: 'Dense Lung Opacity / Airspace Filling',
    terminology: 'Pulmonary airspace opacification',
    short_explanation:
      'An area of increased lung opacity was flagged above the screening threshold.',
    what_it_means:
      'Consolidation refers to an area of the lung that appears denser than usual on an X-ray, potentially because air spaces contain fluid or other material.',
    why_it_matters:
      'It can be associated with conditions such as pneumonia, but other causes are possible.',
    ai_screening_interpretation:
      'The eligible model outputs crossed their configured screening thresholds. This flags radiographic opacity patterns consistent with consolidation labels and does not identify a specific etiology.',
    important_limitations:
      'Consolidation can appear similar to atelectasis, aspiration, hemorrhage, or overlapping anatomical structures on a 2D radiograph. Clinical correlation is required to establish any cause.',
    radiographic_signs: [
      'Dense focal or lobar airspace opacification',
      'Air bronchograms visible within an opacified region',
      'Silhouette sign with obscuration of adjacent cardiac or diaphragmatic borders',
    ],
    review_status: 'MEDICALLY_REVIEWED',
  },
  Pneumonia: {
    explanation_key: 'pneumonia',
    canonical_name: 'Pneumonia',
    patient_friendly_name: 'Lung Airspace Infiltrate Pattern',
    terminology: 'Radiographic pattern labeled as pneumonia',
    short_explanation:
      'A patchy or focal airspace pattern associated with pneumonia training labels was flagged.',
    what_it_means:
      'On a chest X-ray, patterns labeled as pneumonia appear as focal, patchy, or regional areas of increased lung density caused by inflammation or fluid within air spaces.',
    why_it_matters:
      'These imaging patterns require review alongside clinical findings, history, and laboratory testing to evaluate whether an infectious process is present.',
    ai_screening_interpretation:
      'The eligible model outputs crossed their configured screening thresholds. The AI cannot confirm infection or identify microorganisms from radiograph pixels alone.',
    important_limitations:
      'Pneumonia is a clinical-radiographic determination. Non-infectious processes such as atelectasis, aspiration, or localized edema can look identical on plain chest X-rays.',
    radiographic_signs: [
      'Patchy or confluent focal airspace opacity',
      'Segmental or lobar increased attenuation',
      'Possible blunting of adjacent costophrenic angle if parapneumonic fluid coexists',
    ],
    review_status: 'MEDICALLY_REVIEWED',
  },
  Atelectasis: {
    explanation_key: 'atelectasis',
    canonical_name: 'Atelectasis',
    patient_friendly_name: 'Partial Lung Collapse / Volume Loss',
    terminology: 'Pulmonary subsegmental or lobar volume loss',
    short_explanation:
      'Visual features associated with reduced lung expansion or partial collapse were flagged.',
    what_it_means:
      'Atelectasis refers to partial collapse or incomplete expansion of part of a lung, appearing on an X-ray as linear streaks or localized areas of increased density with volume loss.',
    why_it_matters:
      'It can occur from shallow breathing, airway mucus, post-procedure changes, or airway narrowing and should be interpreted by a clinician in clinical context.',
    ai_screening_interpretation:
      'The eligible model outputs crossed their configured screening thresholds. The screening system does not distinguish mild positional under-expansion from obstructing causes.',
    important_limitations:
      'Basilar linear atelectasis is common in shallow-inspiration or portable films and frequently overlaps visually with dependent lung changes, scarring, or consolidation.',
    radiographic_signs: [
      'Linear band-like or triangular parenchymal opacities',
      'Displacement of interlobar fissures toward the affected region',
      'Ipsilateral hemidiaphragm elevation or mild volume shift',
    ],
    review_status: 'MEDICALLY_REVIEWED',
  },
  Pneumothorax: {
    explanation_key: 'pneumothorax',
    canonical_name: 'Pneumothorax',
    patient_friendly_name: 'Air in the Pleural Space',
    terminology: 'Extrapulmonary air in the pleural cavity',
    short_explanation:
      'Patterns resembling air outside the lung within the pleural space were flagged.',
    what_it_means:
      'Pneumothorax refers to the presence of air in the pleural space between the outer surface of the lung and the chest wall, which can reduce normal lung expansion.',
    why_it_matters:
      'Timely review by a clinician or radiologist is important to verify whether pleural air is present and assess clinical urgency.',
    ai_screening_interpretation:
      'The eligible model outputs crossed their configured screening thresholds. This automated flag requires direct inspection of the original full-resolution radiograph.',
    important_limitations:
      'Skin folds, scapular borders, clothing, or external lines and tubing can mimic a pleural line (pseudopneumothorax) on 2D chest radiographs, while subtle apical air may be hard to appreciate.',
    radiographic_signs: [
      'Thin, sharp visceral pleural line separated from the chest wall',
      'Absence of visible peripheral lung markings lateral to the pleural line',
      'Lucency along the apical or lateral pleural margin',
    ],
    review_status: 'MEDICALLY_REVIEWED',
  },
};

export function resolveDiseaseExplanation(
  disease: string,
  backendCatalog?: Record<string, DiseaseExplanationEntry>
): DiseaseExplanationEntry {
  if (backendCatalog && backendCatalog[disease]) {
    return backendCatalog[disease];
  }
  if (disease in DISEASE_EXPLANATION_CATALOG) {
    return DISEASE_EXPLANATION_CATALOG[disease as DiseaseName];
  }
  const normalizedKey = Object.keys(DISEASE_EXPLANATION_CATALOG).find(
    (k) => k.toLowerCase() === disease.trim().toLowerCase()
  ) as DiseaseName | undefined;
  if (normalizedKey) {
    return DISEASE_EXPLANATION_CATALOG[normalizedKey];
  }

  return {
    explanation_key: disease.toLowerCase().replace(/\s+/g, '_'),
    canonical_name: disease,
    patient_friendly_name: disease,
    terminology: null,
    short_explanation: `An algorithmic threshold signal was recorded for ${disease}.`,
    what_it_means: `A verified plain-language definition for ${disease} is not yet available and is marked for clinical review.`,
    why_it_matters: 'Please review this finding with a qualified radiologist or healthcare provider.',
    ai_screening_interpretation:
      'Model score exceeded the configured threshold. Clinical interpretation requires physician oversight.',
    important_limitations:
      'Unverified catalogue entry; do not interpret independently without physician review.',
    radiographic_signs: [],
    review_status: 'REVIEW_REQUIRED',
  };
}
