import React from 'react';
import { useNavigate } from 'react-router-dom';
import { ArrowLeft, Compass } from 'lucide-react';
import { Button } from '../components/ui/Button';
import { EmptyState } from '../components/ui/States';

export const NotFoundPage: React.FC = () => {
  const navigate = useNavigate();
  return (
    <EmptyState
      title="404 — Workspace Route Not Found"
      description="The requested MedVision AI path does not exist. Return to the Medical Intelligence Dashboard or start a new radiograph analysis."
      icon={<Compass size={24} />}
      action={
        <Button variant="primary" onClick={() => navigate('/dashboard')} leftIcon={<ArrowLeft size={15} />}>
          Return to Dashboard
        </Button>
      }
    />
  );
};
