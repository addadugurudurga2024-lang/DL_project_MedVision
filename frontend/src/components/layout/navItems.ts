import type { LucideIcon } from 'lucide-react';
import {
  Activity,
  Cpu,
  FlaskConical,
  GitBranch,
  History,
  Info,
  LayoutDashboard,
  ScanLine,
} from 'lucide-react';

export interface NavItem {
  path: string;
  label: string;
  shortLabel: string;
  description: string;
  icon: LucideIcon;
}

export const SIDEBAR_NAV_ITEMS: NavItem[] = [
  {
    path: '/dashboard',
    label: 'Dashboard',
    shortLabel: 'Dashboard',
    description: 'Medical Intelligence Workspace & live telemetry',
    icon: LayoutDashboard,
  },
  {
    path: '/analysis/new',
    label: 'New X-Ray Analysis',
    shortLabel: 'Analyze',
    description: 'Upload radiograph, run research inference, inspect Grad-CAM & save to MongoDB',
    icon: ScanLine,
  },
  {
    path: '/history',
    label: 'Analysis History',
    shortLabel: 'History',
    description: 'MongoDB-persisted analysis records & score explorer',
    icon: History,
  },
  {
    path: '/model-lab',
    label: 'Model Lab',
    shortLabel: 'Model Lab',
    description: 'DenseNet-121 architecture & multi-label sigmoid explorer',
    icon: Cpu,
  },
  {
    path: '/project-journey',
    label: 'Project Journey',
    shortLabel: 'Journey',
    description: 'End-to-end MedVision AI development timeline (Phases 0–9)',
    icon: GitBranch,
  },
  {
    path: '/system',
    label: 'System Status',
    shortLabel: 'System',
    description: 'Live FastAPI health, model readiness & API contract monitor',
    icon: Activity,
  },
  {
    path: '/about',
    label: 'About MedVision',
    shortLabel: 'About',
    description: 'Research scope, limitations, architecture & safety notice',
    icon: Info,
  },
];

export const ROUTE_META_EXTRAS: Record<string, { title: string; subtitle: string; breadcrumb: string }> = {
  '/explain': {
    title: 'Grad-CAM Explainability Studio',
    subtitle: 'Class-specific spatial attribution targeting DenseNet model.features.norm5',
    breadcrumb: 'Explainability',
  },
};

export const ROUTE_ICONS = {
  explain: FlaskConical,
};
