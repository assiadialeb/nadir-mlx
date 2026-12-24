// Colours and settings of the web interface. Run scripts/build_css.sh after a change.
const tailwindColors = require('tailwindcss/colors');
const plugin = require('tailwindcss/plugin');

// Two themes in the greys and the blue of macOS: [light, dark].
// A shade missing from this table does not exist.
const GREY = {
    50: ['#f5f5f7', '#1e1e20'], 100: ['#ececef', '#343437'], 200: ['#dcdce0', '#3d3d41'],
    300: ['#c4c4c9', '#545459'], 400: ['#707076', '#aeaeb4'], 500: ['#65656b', '#b4b4ba'],
    600: ['#55555b', '#cfcfd4'], 700: ['#3a3a3f', '#e0e0e4'], 800: ['#2a2a2e', '#ededf0'],
    900: ['#1d1d1f', '#f5f5f7'],
};
const BLUE = {
    50: ['#e7f1fc', '#1c2f49'], 100: ['#d3e6fb', '#213d61'], 200: ['#a9cef6', '#2b5287'],
    500: ['#0071e3', '#0a84ff'], 600: ['#0062c4', '#7abcff'], 700: ['#0058b0', '#8cc5ff'],
    800: ['#004a94', '#a8d3ff'], 900: ['#003b76', '#d3e9ff'],
};
const tailwindLight = (family, dark) => Object.fromEntries(
    Object.entries(dark).map(([shade, value]) => [shade, [tailwindColors[family][shade], value]]),
);
const PALETTE = {
    white: ['#ffffff', '#2a2a2d'], // Cards and fields. White text stays white, see textColor.
    slate: GREY,
    gray: { 200: GREY[200], 400: GREY[400] },
    indigo: BLUE,
    emerald: tailwindLight('emerald', {
        50: '#16301f', 100: '#1b4229', 200: '#245c38', 500: '#30d158',
        600: '#4cd973', 700: '#7ce598', 800: '#a9efbc', 900: '#d3f8dd',
    }),
    amber: {
        ...tailwindLight('amber', {
            50: '#362810', 100: '#4a3512', 200: '#6b4c17',
            600: '#ffb340', 700: '#ffc566', 800: '#ffd894', 900: '#ffebc7',
        }),
        700: ['#8a5200', '#ffc566'], // Readable on the sidebar
    },
    rose: {
        ...tailwindLight('rose', {
            50: '#3d1f1e', 100: '#552826', 200: '#7a3633', 500: '#ff453a',
            600: '#ff8a82', 700: '#ffa59f', 800: '#ffc4c0', 900: '#ffe2e0',
        }),
        600: ['#c4271b', '#ff8a82'], // Readable on the sidebar
    },
    sky: tailwindLight('sky', { 50: '#15303a', 200: '#23566a', 700: '#7fd4ef', 800: '#b1e5f6' }),
    violet: tailwindLight('violet', { 50: '#2c2549', 200: '#4d4285', 700: '#bfb0ff' }),
    purple: tailwindLight('purple', { 50: '#352445', 200: '#5f3f7d', 600: '#cf9bff', 700: '#dab5ff' }),
    fuchsia: tailwindLight('fuchsia', { 50: '#40213f', 200: '#733a71', 700: '#f2adf0' }),
};

// Colours with one role: [light, dark]. The chart ones are read by theme.js.
const ROLES = {
    muted: ['#c4c4c9', '#aeaeb4'], // text-slate-300
    toast: ['#1d1d1f', '#48484c'],
    terminal: ['#1d1d1f', '#141416'],
    side: ['#ececef', '#262629'], // The sidebar and the details panel
    'button-start': ['#0071e3', '#0071e3'], // from-indigo-500, under white text
    'chart-text': ['#65656b', '#cfcfd4'],
    'chart-axis': ['#000000', '#ffffff'],
    'chart-grid': ['#ececef', '#3d3d41'],
    'chart-indigo': ['#0071e3', '#4da3ff'],
    'chart-violet': ['#7a5af0', '#b3a1ff'],
    'chart-emerald': ['#059669', '#34d399'],
    'chart-slate': ['#65656b', '#aeaeb4'],
    'chart-amber': ['#b45309', '#fbbf24'],
    'chart-orange': ['#d97706', '#fbbf24'],
    // The series of one chart, in this order: neighbours stay easy to tell apart for the colour-blind.
    'chart-1': ['#257de0', '#338ced'],
    'chart-2': ['#f47230', '#e76624'],
    'chart-3': ['#00b894', '#00a888'],
    'chart-other': ['#9a9aa1', '#8e8e95'],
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
for (const [family, shades] of Object.entries(PALETTE)) {
    colors[family] = Array.isArray(shades)
        ? define(family, ...shades)
        : Object.fromEntries(Object.entries(shades).map(
            ([shade, pair]) => [shade, define(`${family}-${shade}`, ...pair)],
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
    content: [
        'orchestrator/templates/**/*.html',
        'orchestrator/static/orchestrator/js/*.js',
        'orchestrator/mac_model_fit.py',
    ],
    theme: {
        colors,
        extend: {
            backgroundColor: {
                indigo: { 600: '#0071e3', 700: '#0062c4' },
                side: themed('side'),
                rose: fixed('rose', 500, 600, 700),
                emerald: fixed('emerald', 400, 500),
                amber: fixed('amber', 400, 500),
                purple: fixed('purple', 600),
                toast: themed('toast'),
                terminal: themed('terminal'),
                'terminal-selection': '#3a3a3f',
                overlay: '#000000',
            },
            textColor: { white: '#fff', slate: { 300: themed('muted') }, terminal: '#d6d6da' },
            gradientColorStops: {
                indigo: { 500: themed('button-start'), 600: '#0062c4' },
                purple: { 600: '#0071e3', 700: '#0062c4' },
            },
            ringColor: { DEFAULT: '#0a84ff' },
            fontFamily: { // Outfit is for a browser on another system than macOS.
                sans: ['-apple-system', 'BlinkMacSystemFont', 'Outfit', 'sans-serif'] },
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
