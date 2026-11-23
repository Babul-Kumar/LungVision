/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        brand: {
          bg: '#F3F6FA',
          card: '#FFFFFF',
          text: '#201536',
          muted: '#74688B',
          accent: '#F59E0B',
          hover: '#D97706',
          success: '#10B981',
          warning: '#F59E0B',
          error: '#EF4444',
          border: '#E2E8F0',
        },
        aubergine: {
          950: '#0b0512',
          900: '#140a21',
          850: '#1a0e2b',
          800: '#201536',
          700: '#331c54',
          600: '#482776',
          500: '#6b3ba8',
        },
        marigold: {
          50: '#fffbeb',
          100: '#fef3c7',
          200: '#fde68a',
          300: '#fcd34d',
          400: '#fbbf24',
          500: '#f59e0b',
          600: '#d97706',
          700: '#b45309',
          800: '#92400e',
        },
        silver: {
          50: '#ffffff',
          100: '#f8fafc',
          200: '#f3f6fa',
          300: '#e2e8f0',
          400: '#cbd5e1',
          500: '#94a3b8',
          600: '#74688b',
        },
        medical: {
          bg: '#f3f6fa',              // Luminous Clean Medical Background
          surface: '#ffffff',         // Pure White Card Surface
          card: '#ffffff',            // Crisp White Card Surface
          hover: '#f8fafc',           // Soft Silver Hover
          border: '#e2e8f0',          // Hairline Light Gray Border
          'border-active': '#d97706', // Primary Active Border
          cyan: '#f59e0b',            // Primary Accent
          teal: '#201536',            // Deep Navy/Purple Typography
          marigold: '#f59e0b',        // Primary Amber Accent
          silver: '#f3f6fa',          // Background Base
          aubergine: '#201536',       // Deep Navy/Purple
          blue: '#f59e0b',
          amber: '#f59e0b',
          rose: '#ef4444',            // Error / Alert
          emerald: '#10b981',         // Success
          text: '#201536',            // Primary Typography
          muted: '#74688b',           // Secondary Typography
          subtle: '#74688b',          // Supporting Descriptions
        }
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'monospace'],
        classic: ['Cinzel', 'Playfair Display', 'Georgia', 'serif'],
      }
    },
  },
  plugins: [],
}

