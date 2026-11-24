import { DiseaseName } from './xray';
import { DISEASE_EXPLANATION_CATALOG } from '@/data/diseaseCatalog';

export interface DiseaseClinicalProfile {
  name: DiseaseName;
  patientFriendlyName: string;
  whatItIs: string;
  clinicalMeaning: string;
  modelScoreMeaning: string;
  thresholdMeaning: string;
  diagnosticCaveat: string;
  radiographicSigns: string[];
  calibratedThreshold: number;
}

export interface GlossaryTerm {
  term: string;
  category: 'clinical' | 'technical' | 'regulatory';
  shortDefinition: string;
  detailedExplanation: string;
}

const REFERENCE_THRESHOLDS: Record<DiseaseName, number> = {
  Cardiomegaly: 0.950195,
  Edema: 0.876953,
  Consolidation: 0.73291,
  Pneumonia: 0.75293,
  Atelectasis: 0.749512,
  Pneumothorax: 0.58252,
};

function buildProfile(disease: DiseaseName): DiseaseClinicalProfile {
  const cat = DISEASE_EXPLANATION_CATALOG[disease];
  const tau = REFERENCE_THRESHOLDS[disease];
  return {
    name: disease,
    patientFriendlyName: cat.patient_friendly_name,
    whatItIs: cat.what_it_means,
    clinicalMeaning: cat.why_it_matters,
    modelScoreMeaning: cat.ai_screening_interpretation,
    thresholdMeaning: `The reference operating cutoff is calibrated on validation radiographs (NIH reference cutoff ${(tau * 100).toFixed(2)}%, or architecture/cohort-specific profile when declared) to separate higher pattern activations from baseline noise.`,
    diagnosticCaveat: cat.important_limitations,
    radiographicSigns: cat.radiographic_signs,
    calibratedThreshold: tau,
  };
}

export const DISEASE_CLINICAL_PROFILES: Record<DiseaseName, DiseaseClinicalProfile> = {
  Cardiomegaly: buildProfile('Cardiomegaly'),
  Edema: buildProfile('Edema'),
  Consolidation: buildProfile('Consolidation'),
  Pneumonia: buildProfile('Pneumonia'),
  Atelectasis: buildProfile('Atelectasis'),
  Pneumothorax: buildProfile('Pneumothorax'),
};

export const MEDICAL_GLOSSARY: GlossaryTerm[] = [
  {
    term: 'Model Probability',
    category: 'technical',
    shortDefinition: 'Continuous mathematical output between 0.00 and 1.00 produced by the neural network.',
    detailedExplanation: 'Computed using the Sigmoid activation function applied to raw model logits. A probability of 0.75 does NOT mean a 75% clinical chance the patient has the disease; it indicates where the model’s internal pattern activation lies on a 0 to 1 scale.',
  },
  {
    term: 'Calibrated Decision Threshold',
    category: 'technical',
    shortDefinition: 'A pre-set cutoff point used to convert a continuous probability into an experimental flag.',
    detailedExplanation: 'Determined using Youden’s J statistic (Sensitivity + Specificity - 1) on the held-out NIH ChestX-ray14 dataset. If a model output is above this cutoff, it produces an experimental flag; below it, no flag is produced.',
  },
  {
    term: 'Experimental Threshold Flag',
    category: 'technical',
    shortDefinition: 'A binary true/false indicator showing whether the model probability met or exceeded the calibration threshold.',
    detailedExplanation: 'This is an algorithmic flag created for benchmark research and triage testing. It is NOT a clinical diagnosis and does not confirm pathology.',
  },
  {
    term: 'Clinical Diagnosis',
    category: 'clinical',
    shortDefinition: 'A comprehensive medical determination made by a licensed healthcare provider.',
    detailedExplanation: 'Synthesizes physical examination, medical history, vital signs, laboratory tests, and multi-view imaging interpreted by a qualified radiologist. An AI model output alone cannot make a clinical diagnosis.',
  },
  {
    term: 'AUROC (Area Under ROC Curve)',
    category: 'technical',
    shortDefinition: 'A metric measuring the model’s ability to discriminate between patients with and without a condition.',
    detailedExplanation: 'Ranges from 0.5 (random guessing) to 1.0 (perfect classification). DenseNet121 achieved an overall macro AUROC of 0.8206 on the NIH held-out test split, but dropped to 0.6277 when tested on external Stanford CheXpert data due to domain shift.',
  },
  {
    term: 'Youden Index (J)',
    category: 'technical',
    shortDefinition: 'An objective mathematical criterion for selecting optimal decision thresholds.',
    detailedExplanation: 'Defined as J = Sensitivity + Specificity - 1. It identifies the operating threshold on the Receiver Operating Characteristic (ROC) curve where the balance between true positives and false positives is maximized.',
  },
  {
    term: 'Domain Shift',
    category: 'technical',
    shortDefinition: 'Performance degradation when an AI model encounters data from a different hospital or scanner.',
    detailedExplanation: 'Occurs because different hospitals utilize different X-ray machines, beam energies, patient demographics, and radiologist labeling guidelines. A model performing with 0.82 AUROC on NIH may perform with 0.62 AUROC on CheXpert.',
  },
  {
    term: 'PA Projection (Posteroanterior)',
    category: 'clinical',
    shortDefinition: 'Standard chest X-ray taken with X-rays traveling from the patient’s back to the chest detector.',
    detailedExplanation: 'The gold standard for thoracic imaging. Minimizes heart magnification and allows clear assessment of lung fields and cardiac borders.',
  },
  {
    term: 'AP Projection (Anteroposterior)',
    category: 'clinical',
    shortDefinition: 'Chest X-ray taken with X-rays passing from the front of the chest to a detector placed behind the back.',
    detailedExplanation: 'Commonly used in portable or bedbound ICU examinations. Naturally causes geometric magnification of the heart silhouette, often mimicking cardiomegaly.',
  },
  {
    term: 'Lateral Chest Radiograph',
    category: 'clinical',
    shortDefinition: 'Side-view chest X-ray that provides three-dimensional depth perspective.',
    detailedExplanation: 'Crucial for inspecting anatomical regions obscured on frontal views: the retrosternal clear space, retrocardiac space, and posterior costophrenic angles.',
  },
];
