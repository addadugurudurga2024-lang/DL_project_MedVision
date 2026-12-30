import React from 'react';
import { GradCamWorkspace } from '../components/explainability/GradCamWorkspace';
import { DisclaimerBanner } from '../components/ui/States';

export const ExplainabilityPage: React.FC = () => {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      <DisclaimerBanner />
      <GradCamWorkspace initialClass="Cardiomegaly" />
    </div>
  );
};
