import { create } from 'zustand';
import { HealthResponse, ReadinessResponse } from '@/types/api';
import { healthApi } from '@/services/api/healthApi';

interface Notification {
  id: string;
  type: 'info' | 'success' | 'warning' | 'error';
  message: string;
}

interface AppState {
  health: HealthResponse | null;
  readiness: ReadinessResponse | null;
  isBackendOnline: boolean;
  activeScanId: string;
  userExperienceMode: 'patient' | 'doctor';
  sidebarCollapsed: boolean;
  notifications: Notification[];
  fetchHealth: () => Promise<void>;
  setActiveScanId: (id: string) => void;
  setUserExperienceMode: (mode: 'patient' | 'doctor') => void;
  toggleSidebarCollapsed: () => void;
  setSidebarCollapsed: (collapsed: boolean) => void;
  addNotification: (type: Notification['type'], message: string) => void;
  removeNotification: (id: string) => void;
}

const SIDEBAR_PREF_KEY = 'lungvision_sidebar_collapsed';
const MODE_PREF_KEY = 'lungvision_view_mode';

const getInitialSidebarState = (): boolean => {
  try {
    return localStorage.getItem(SIDEBAR_PREF_KEY) === 'true';
  } catch {
    return false;
  }
};

const getInitialModeState = (): 'patient' | 'doctor' => {
  try {
    const val = localStorage.getItem(MODE_PREF_KEY);
    return val === 'doctor' ? 'doctor' : 'patient';
  } catch {
    return 'patient';
  }
};

export const useAppStore = create<AppState>((set, get) => ({
  health: null,
  readiness: null,
  isBackendOnline: false,
  activeScanId: 'demo_thoracic_scan',
  userExperienceMode: getInitialModeState(),
  sidebarCollapsed: getInitialSidebarState(),
  notifications: [],

  toggleSidebarCollapsed: () => {
    const nextState = !get().sidebarCollapsed;
    try {
      localStorage.setItem(SIDEBAR_PREF_KEY, String(nextState));
    } catch {
      // Ignored
    }
    set({ sidebarCollapsed: nextState });
  },

  setSidebarCollapsed: (collapsed: boolean) => {
    try {
      localStorage.setItem(SIDEBAR_PREF_KEY, String(collapsed));
    } catch {
      // Ignored
    }
    set({ sidebarCollapsed: collapsed });
  },

  fetchHealth: async () => {
    try {
      const [h, r] = await Promise.all([
        healthApi.getHealth().catch(() => null),
        healthApi.getReady().catch(() => null),
      ]);
      set({
        health: h,
        readiness: r,
        isBackendOnline: !!(h && h.status === 'healthy'),
      });
    } catch {
      set({
        health: null,
        readiness: null,
        isBackendOnline: false,
      });
    }
  },

  setActiveScanId: (id: string) => set({ activeScanId: id }),

  setUserExperienceMode: (mode: 'patient' | 'doctor') => {
    try {
      localStorage.setItem(MODE_PREF_KEY, mode);
    } catch {
      // Ignored
    }
    set({ userExperienceMode: mode });
  },

  addNotification: (type, message) => {
    const id = Math.random().toString(36).substring(2, 9);
    set((state) => ({
      notifications: [...state.notifications, { id, type, message }],
    }));
    setTimeout(() => {
      get().removeNotification(id);
    }, 5000);
  },

  removeNotification: (id) =>
    set((state) => ({
      notifications: state.notifications.filter((n) => n.id !== id),
    })),
}));

