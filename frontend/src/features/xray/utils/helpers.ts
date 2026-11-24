export function getDiseaseExplanationKey(disease: string): string {
  return (disease || 'unknown').trim().toLowerCase().replace(/\s+/g, '_');
}

export function formatShortModelName(displayName: string, modelId?: string): string {
  const idLower = (modelId || '').toLowerCase();
  const nameLower = (displayName || '').toLowerCase();
  if (idLower.includes('phase7') || nameLower.includes('phase 7')) {
    return 'Phase 7 MultiScale';
  }
  if (idLower.includes('phase10a') || nameLower.includes('phase 10a')) {
    return 'Phase 10A MultiScale';
  }
  if (idLower.includes('densenet121') || nameLower.includes('densenet121')) {
    return 'DenseNet121 NIH';
  }
  if (idLower.includes('blur_augmented') || nameLower.includes('blur-augmented')) {
    return 'Blur-Aug ResNet-18';
  }
  if (idLower.includes('original_resnet18') || nameLower.includes('original resnet')) {
    return 'Original ResNet-18';
  }
  return displayName || modelId || 'Unknown Model';
}
