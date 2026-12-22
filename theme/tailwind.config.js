// Colours and settings of the web interface. Run scripts/build_css.sh after a change.
const tailwindColors = require('tailwindcss/colors');
const plugin = require('tailwindcss/plugin');

// The light theme uses Tailwind's own colours. The dark theme is defined here and only here:
// a shade missing from this table does not exist, in either theme.
const DARK = {
    white: '#0f172a', // Cards and fields. White text stays white, see textColor.
    slate: {
        50: '#020617', 100: '#1e293b', 200: '#334155', 300: '#475569', 400: '#94a3b8',
        500: '#94a3b8', 600: '#cbd5e1', 700: '#e2e8f0', 800: '#f1f5f9', 900: '#f8fafc',
    },
    gray: { 200: '#334155', 400: '#94a3b8' },
    indigo: {
        50: '#1e1b4b', 100: '#312e81', 200: '#3730a3', 500: '#6366f1',
        600: '#a5b4fc', 700: '#a5b4fc', 800: '#c7d2fe', 900: '#e0e7ff',
    },
    emerald: {
        50: '#022c22', 100: '#064e3b', 200: '#065f46', 500: '#10b981',
        600: '#34d399', 700: '#6ee7b7', 800: '#a7f3d0', 900: '#d1fae5',
    },
    amber: {
        50: '#2e1a05', 100: '#451a03', 200: '#78350f',
        600: '#fbbf24', 700: '#fcd34d', 800: '#fde68a', 900: '#fef3c7',
    },
    rose: {
        50: '#3b0716', 100: '#5c0a22', 200: '#881337', 500: '#f43f5e',
        600: '#fb7185', 700: '#fda4af', 800: '#fecdd3', 900: '#ffe4e6',
    },
    sky: { 50: '#082f49', 200: '#075985', 700: '#7dd3fc', 800: '#bae6fd' },
    violet: { 50: '#2e1065', 200: '#5b21b6', 700: '#c4b5fd' },
    purple: { 50: '#3b0764', 200: '#6b21a8', 600: '#c084fc', 700: '#d8b4fe' },
    fuchsia: { 50: '#4a044e', 200: '#86198f', 700: '#f0abfc' },
};

// Colours with one role: [light, dark]. The chart ones are read by theme.js.
const ROLES = {
    muted: ['#cbd5e1', '#94a3b8'], // text-slate-300
    toast: ['#0f172a', '#334155'],
    terminal: ['#0f172a', '#020617'],
    'button-start': ['#6366f1', '#4f46e5'], // from-indigo-500, under white text
    'chart-text': ['#666666', '#cbd5e1'],
    'chart-axis': ['#000000', '#ffffff'],
    'chart-grid': ['#f1f5f9', '#1e293b'],
    'chart-indigo': ['#4f46e5', '#818cf8'],
    'chart-violet': ['#6366f1', '#a5b4fc'],
    'chart-emerald': ['#059669', '#34d399'],
    'chart-slate': ['#64748b', '#94a3b8'],
    'chart-amber': ['#b45309', '#fbbf24'],
    'chart-orange': ['#d97706', '#fbbf24'],
};

const channels = (hex) => {
    const full = hex.length === 4 ? hex.replace(/[0-9a-f]/gi, '$&$&') : hex;
    return [1, 3, 5].map((start) => Number.parseInt(full.slice(start, start + 2), 16)).join(' ');
};
const themed = (name) => `rgb(var(--${name}) / <alpha-value>)`;

const variables = { light: {}, dark: {} };
const define = (name, light, dark) => {
    variables.light[`--${name}`] = channels(light);
    variables.dark[`--${name}`] = channels(dark);
    return themed(name);
};

const colors = { transparent: 'transparent', current: 'currentColor', inherit: 'inherit' };
for (const [family, dark] of Object.entries(DARK)) {
    colors[family] = typeof dark === 'string'
        ? define(family, tailwindColors[family], dark)
        : Object.fromEntries(Object.entries(dark).map(
            ([shade, value]) => [shade, define(`${family}-${shade}`, tailwindColors[family][shade], value)],
        ));
}
for (const [name, [light, dark]] of Object.entries(ROLES)) define(name, light, dark);

// Buttons and status dots keep the same colour in both themes.
const fixed = (family, ...shades) => Object.fromEntries(
    shades.map((shade) => [shade, tailwindColors[family][shade]]),
);

/** @type {import('tailwindcss').Config} */
module.exports = {
    // Every file that names a class. orchestrator/tests/test_theme.py checks that none is missing.
    content: ['orchestrator/templates/**/*.html', 'orchestrator/mac_model_fit.py'],
    theme: {
        colors,
        extend: {
            backgroundColor: {
                indigo: fixed('indigo', 600, 700),
                rose: fixed('rose', 500, 600, 700),
                emerald: fixed('emerald', 400, 500),
                amber: fixed('amber', 400, 500),
                purple: fixed('purple', 600),
                toast: themed('toast'),
                terminal: themed('terminal'),
                'terminal-selection': '#1e293b',
                overlay: '#0f172a',
            },
            textColor: { white: '#fff', slate: { 300: themed('muted') }, terminal: '#cbd5e1' },
            gradientColorStops: {
                indigo: { 500: themed('button-start'), ...fixed('indigo', 600) },
                purple: fixed('purple', 600, 700),
            },
            ringColor: { DEFAULT: '#3b82f6' },
            fontFamily: { sans: ['Outfit', 'sans-serif'] },
            fontSize: { xxs: ['0.625rem', { lineHeight: '1.45' }] },
        },
    },
    plugins: [
        plugin(({ addBase }) => addBase({
            ':root': { 'color-scheme': 'light', ...variables.light },
            ':root.dark': { 'color-scheme': 'dark', ...variables.dark },
        })),
    ],
};
