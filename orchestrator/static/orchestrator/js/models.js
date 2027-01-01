// The Models page: the details panel, and the options, stop and delete sheets.
(() => {
    const CHECK_MS = 2000;
    const QUANTIZED_DRAFT = /(qat|[-_]4bit|[-_]8bit)/i;
    const GROUPS = { model_id: 'basics', gateway_aliases: 'basics', host: 'network' };
    const WIDE = ['model_id', 'gateway_aliases', 'voice_description'];
    const CHOSEN_BY = {
        author: 'recommended by the author of the model',
        this_mac: 'chosen for this model and this Mac',
        engine: 'the choice of the engine',
    };

    const byId = (id) => document.getElementById(id);
    let data = JSON.parse(byId('models-page-data').textContent);
    const page = byId('models-page');
    const list = page.querySelector('.models-list');
    const form = byId('options-form');
    const advanced = byId('options-advanced');
    const modeSelect = byId('options-mode');
    const profileSelect = byId('options-profile');
    let current = null; // What the options sheet shows: { name, server, isOn }
    let touched = false;

    // --- Details panel ---

    function select(key, open) {
        const details = [...page.querySelectorAll('[data-details]')];
        const shown = details.find((item) => item.dataset.details === key) ?? details[0];
        if (!shown) return;
        for (const item of details) item.hidden = item !== shown;
        for (const row of page.querySelectorAll('[data-row]')) {
            row.toggleAttribute('data-selected', row.dataset.row === shown.dataset.details);
        }
        page.toggleAttribute('data-open', open);
        remember('nadir-model', shown.dataset.details);
        remember('nadir-model-open', open ? '1' : '');
    }

    function remember(key, value) {
        try {
            sessionStorage.setItem(key, value);
        } catch {
            // Storage is blocked: the choice is lost with the page.
        }
    }

    function remembered(key) {
        try {
            return sessionStorage.getItem(key);
        } catch {
            return null;
        }
    }

    // --- Fields of the options sheet ---

    function savedValue(field, mode, config) {
        if (field.name === 'enable_thinking') {
            const options = config.advanced ?? {};
            const holder = mode === 'TEXT' ? options.chat_template_args : options;
            return holder?.enable_thinking;
        }
        if (data.inAdvanced.includes(field.name)) return config.advanced?.[field.name];
        return field.section === 'ops' ? config.ops?.[field.name] : config[field.name];
    }

    function setValue(input, value) {
        if (input.type === 'checkbox') input.checked = Boolean(value);
        else if (typeof value === 'boolean') input.value = value ? 'on' : 'off';
        else input.value = Array.isArray(value) ? value.join(', ') : value ?? '';
    }

    function createChoice(field) {
        const input = document.createElement('select');
        for (const { value, label } of field.choices) input.append(new Option(label, value));
        return input;
    }

    function createEntry(field) {
        const input = document.createElement('input');
        input.type = ['number', 'checkbox'].includes(field.widget) ? field.widget : 'text';
        if (input.type === 'checkbox') {
            input.className = 'switch';
            input.setAttribute('role', 'switch');
        }
        if (field.placeholder) input.placeholder = field.placeholder;
        if (field.min != null) input.min = field.min;
        if (field.max != null) input.max = field.max;
        if (field.step != null) input.step = field.step;
        return input;
    }

    function createInput(field) {
        const input = field.choices.length ? createChoice(field) : createEntry(field);
        if (input.type !== 'checkbox') input.className = WIDE.includes(field.name) ? 'field field--wide' : 'field';
        input.id = `config_${field.name}`;
        input.name = `config_${field.name}`;
        return input;
    }

    /** What the server uses when the field is empty, and who chose it. */
    function valueWhenEmpty(field) {
        const values = data.whenEmpty.servers[current.server] ?? data.whenEmpty.models[current.name];
        return values?.[field.name];
    }

    function createRow(field, value) {
        const row = document.createElement('div');
        row.className = 'setting';
        row.id = `row_${field.name}`;
        const label = document.createElement('label');
        label.htmlFor = `config_${field.name}`;
        label.textContent = field.label;
        const empty = valueWhenEmpty(field);
        const helpText = [field.help_text, empty && `Empty: ${empty.value}, ${CHOSEN_BY[empty.source]}.`]
            .filter(Boolean).join(' ');
        if (helpText) {
            const help = document.createElement('span');
            help.className = 'setting-help';
            help.textContent = helpText;
            label.append(help);
        }
        const input = createInput(field);
        if (empty) input.placeholder = empty.value;
        setValue(input, value ?? field.default);
        row.append(label, input);
        return row;
    }

    function syncIdleMinutes() {
        const mode = byId('config_lifecycle_mode');
        const row = byId('row_idle_minutes');
        if (mode && row) row.hidden = mode.value !== 'on_demand';
    }

    /** A model that always thinks has levels, the others can think or not. */
    function fieldsOf(mode) {
        const elsewhere = data.elsewhere[current.server];
        const alwaysThinks = elsewhere?.alwaysThinks ?? data.alwaysThink.includes(current.name);
        const others = alwaysThinks ? ['enable_thinking', 'thinking_budget'] : ['reasoning_effort'];
        const hidden = [...others, ...elsewhere?.kept ?? []];
        const fields = elsewhere?.fields ?? data.ownFields[mode]?.[current.name] ?? data.fields[mode] ?? [];
        return fields.filter((field) => !hidden.includes(field.name));
    }

    /** One engine serves the models that see, and those made to translate. */
    function kindOf(mode) {
        const translates = mode === 'MULTIMODAL' && fieldsOf(mode).some((field) => field.name === 'target_language');
        return data.kinds[translates ? 'TRANSLATION' : mode] ?? mode;
    }

    function renderFields(mode, config) {
        const groups = {};
        for (const box of form.querySelectorAll('[data-fields]')) {
            box.replaceChildren();
            groups[box.dataset.fields] = box;
        }
        for (const field of fieldsOf(mode)) {
            const style = data.sampling.includes(field.name) ? 'style' : 'main';
            const group = field.section === 'ops' ? 'ops' : GROUPS[field.name] ?? style;
            groups[group].append(createRow(field, savedValue(field, mode, config)));
        }
        byId('options-style').hidden = !groups.style.childElementCount;
        byId('options-main').hidden = !groups.main.childElementCount;
        byId('config_lifecycle_mode')?.addEventListener('change', syncIdleMinutes);
        syncIdleMinutes();
        const keys = (data.advancedKeys[mode] ?? []).filter((key) => !byId(`config_${key}`));
        byId('options-keys').textContent = keys.length
            ? `Allowed: ${keys.join(', ')}`
            : 'Nothing more to set for this kind of model.';
    }

    // --- All settings (JSON) ---

    /** The object typed by the user, or null when it is not valid JSON. */
    function readAdvanced() {
        try {
            return JSON.parse(advanced.value.trim() || '{}');
        } catch {
            return null;
        }
    }

    function writeAdvanced(value) {
        advanced.value = Object.keys(value).length ? JSON.stringify(value, null, 2) : '';
    }

    /** What has its own field is left out of the JSON. */
    function withoutFields(options) {
        const copy = structuredClone(options ?? {});
        for (const name of ['enable_thinking', ...data.inAdvanced]) {
            if (byId(`config_${name}`)) delete copy[name];
        }
        if (copy.chat_template_args) {
            delete copy.chat_template_args.enable_thinking;
            if (!Object.keys(copy.chat_template_args).length) delete copy.chat_template_args;
        }
        return copy;
    }

    /** What the user typed stays. */
    function fillMissing(typed, values) {
        for (const [key, value] of Object.entries(values)) {
            if (typed[key] == null || typed[key] === '') typed[key] = value;
        }
    }

    function applyDefaults(defaults) {
        for (const [key, value] of Object.entries(defaults ?? {})) {
            const input = key === 'advanced' ? null : byId(`config_${key}`);
            if (input) setValue(input, value);
        }
        const typed = readAdvanced();
        if (!typed || !defaults?.advanced) return;
        fillMissing(typed, defaults.advanced);
        writeAdvanced(typed);
    }

    // --- Fast generation (MTP) with a second, small model ---

    function suggestAssistant(mode) {
        const hint = byId('options-mtp');
        const assistant = mode === 'MULTIMODAL' ? data.mtpAssistants[current.name] : null;
        const typed = readAdvanced();
        const wanted = Boolean(assistant && typed && String(typed.draft_kind).toLowerCase() === 'mtp');
        hint.hidden = !wanted;
        if (!wanted) return;
        if (!typed.draft_model) {
            typed.draft_model = assistant;
            writeAdvanced(typed);
        }
        hint.textContent = assistant === current.name
            ? 'Faster with the accelerator included in this model.'
            : `Faster with ${assistant}. You can change it in All settings.`;
    }

    function warnAboutDraft() {
        const typed = readAdvanced();
        const isMtp = String(typed?.draft_kind).toLowerCase() === 'mtp';
        const warning = byId('options-mtp-warning');
        warning.hidden = !(isMtp && typed.draft_model !== current.name && QUANTIZED_DRAFT.test(typed.draft_model ?? ''));
        warning.textContent = 'This draft_model is compressed (qat, 4bit or 8bit): it stops the server. Choose a bf16 one.';
    }

    /** Some Qwen4 versions cannot write a conversation without the code that comes with them. */
    function askForCode() {
        const allowed = byId('config_trust_remote_code');
        byId('options-code').hidden = !allowed || allowed.checked || !data.needCode.includes(current.name);
    }

    // --- Options sheet ---

    function fillNew(mode) {
        renderFields(mode, {});
        writeAdvanced({});
        applyDefaults(data.defaults[mode]?.[current.name]);
        const name = byId('config_model_id');
        if (name && !name.value) name.value = current.name;
        suggestAssistant(mode);
    }

    function fillProfiles(mode) {
        const profiles = data.profiles[mode]?.[current.name] ?? [];
        profileSelect.replaceChildren(
            new Option('Standard', ''),
            ...profiles.map(({ id, label }) => new Option(label, id)),
        );
        // For a saved server, a profile would replace what the user set.
        byId('options-profile-row').hidden = !profiles.length || Boolean(current.server);
    }

    function fill(mode) {
        if (current.server) {
            const config = data.configs[current.server] ?? {};
            renderFields(mode, config);
            writeAdvanced(withoutFields(config.advanced));
        } else {
            fillNew(mode);
        }
        fillProfiles(mode);
        warnAboutDraft();
        askForCode();
    }

    function showButtons() {
        const { server, isOn } = current;
        const isElsewhere = server in data.elsewhere;
        byId('options-duplicate').hidden = !server || isElsewhere;
        byId('options-network').hidden = isElsewhere;
        const isCopy = Boolean(data.elsewhere[server]?.isCopy);
        for (const id of ['options-basics', 'options-ops']) byId(id).hidden = isCopy;
        byId('options-save').hidden = !server || isOn;
        let label = 'Start';
        if (server) label = isOn ? 'Save and Restart' : 'Save and Start';
        byId('options-start').textContent = label;
        byId('options-note').textContent = isOn
            ? 'It restarts to use the new options: your apps wait a moment.'
            : '';
    }

    function describeProfile() {
        const meta = data.registry[current.name] ?? {};
        const parts = [meta.family_id, meta.upstream].filter(Boolean);
        byId('options-registry').textContent = parts.length ? `Known model: ${parts.join(' · ')}` : '';
    }

    function prepare(button) {
        const { options, start, mode, server, port, url } = button.dataset;
        current = { name: options ?? start, server, isOn: 'on' in button.dataset };
        form.action = url ?? form.dataset.startUrl;
        form.dataset.memory = button.dataset.memory ?? '';
        form.dataset.memoryName = current.name;
        byId('options-title').textContent = button.dataset.title ?? current.name;
        byId('options-model').value = current.name;
        byId('options-port').value = port ?? '';
        const modes = new Set([...(data.modes[current.name] ?? []), mode]);
        modeSelect.replaceChildren(...[...modes].map((item) => new Option(kindOf(item), item)));
        modeSelect.value = mode;
        describeProfile();
        fill(mode);
        showButtons();
        return modes.size;
    }

    function duplicate() {
        current = { name: current.name, isOn: false };
        form.action = form.dataset.startUrl;
        byId('options-port').value = '';
        const name = byId('config_model_id');
        name.value = `${name.value || current.name}-2`;
        byId('config_gateway_aliases').value = '';
        fillProfiles(modeSelect.value);
        showButtons();
        byId('options-note').textContent = 'A second server for this model, with its own name and options.';
        name.focus();
    }

    /** Turned on for the first time: with one possible use, there is nothing to ask. */
    function start(button) {
        const choices = prepare(button);
        if (choices > 1) {
            byId('options-sheet').showModal();
            return;
        }
        if (form.dataset.memory) {
            askMemory(form);
            return;
        }
        button.disabled = true;
        form.submit();
    }

    /** The model may be too large with those already running: the user decides. */
    function askMemory(target) {
        const sheet = byId('memory-sheet');
        sheet.querySelector('[data-name]').textContent = target.dataset.memoryName;
        sheet.querySelector('[data-text]').textContent = target.dataset.memory;
        const button = byId('memory-start');
        button.disabled = false;
        button.onclick = () => { button.disabled = true; target.submit(); };
        sheet.showModal();
    }

    // --- Stop and delete ---

    function askStop(button) {
        const sheet = byId('stop-sheet');
        sheet.querySelector('form').action = button.dataset.stop;
        sheet.querySelector('[data-name]').textContent = button.dataset.name;
        for (const text of sheet.querySelectorAll('[data-when]')) {
            text.hidden = text.dataset.when !== button.dataset.when;
        }
        sheet.showModal();
    }

    function askDelete(button) {
        const sheet = byId('delete-sheet');
        const { model, size, serverUrl } = button.dataset;
        const hasFiles = !('noFiles' in button.dataset);
        const target = sheet.querySelector('form');
        const [settings, files] = target.elements.what;
        const setAction = () => { target.action = files.checked ? target.dataset.modelUrl : serverUrl; };
        sheet.querySelector('[data-name]').textContent = model;
        sheet.querySelector('[data-size]').textContent = size ? `Frees ${size}.` : '';
        sheet.querySelector('[data-settings-choice]').hidden = !serverUrl;
        sheet.querySelector('[data-files-choice]').hidden = !hasFiles;
        target.elements.model_name.value = model;
        settings.checked = Boolean(serverUrl);
        files.checked = !serverUrl;
        settings.onchange = setAction;
        files.onchange = setAction;
        setAction();
        sheet.showModal();
    }

    function askDeleteElsewhere(button) {
        const sheet = byId('mac-delete-sheet');
        sheet.querySelector('form').action = button.dataset.deleteElsewhere;
        sheet.querySelector('[data-name]').textContent = button.dataset.name;
        sheet.querySelector('[data-mac]').textContent = button.dataset.mac;
        sheet.showModal();
    }

    // --- Events ---

    const actions = {
        select: (button) => select(button.dataset.select, true),
        // The window that shows the part of each Mac, before any other question.
        share: (button) => byId(button.dataset.share).showModal(),
        options: (button) => { prepare(button); byId('options-sheet').showModal(); },
        start,
        delete: askDelete,
        deleteElsewhere: askDeleteElsewhere,
        close: (button) => button.closest('dialog').close(),
    };

    document.addEventListener('click', (event) => {
        const button = event.target.closest('button');
        if (!button) return;
        if ('stop' in button.dataset) {
            event.preventDefault();
            askStop(button);
            return;
        }
        if (button.id === 'details-back') select(remembered('nadir-model'), false);
        const action = Object.keys(actions).find((name) => name in button.dataset);
        if (action) actions[action](button);
    });

    document.addEventListener('submit', (event) => {
        if (event.target.dataset.share) {
            event.preventDefault();
            byId(event.target.dataset.share).showModal();
            return;
        }
        if (!event.target.dataset.memory || event.submitter?.id === 'options-save') return;
        event.preventDefault();
        askMemory(event.target);
    });
    byId('options-duplicate').addEventListener('click', duplicate);
    byId('options-save').addEventListener('click', () => { byId('options-restart').disabled = true; });
    byId('options-start').addEventListener('click', () => { byId('options-restart').disabled = false; });
    modeSelect.addEventListener('change', () => fill(modeSelect.value));
    advanced.addEventListener('input', warnAboutDraft);
    profileSelect.addEventListener('change', () => {
        const mode = modeSelect.value;
        const profile = data.profiles[mode]?.[current.name]?.find(({ id }) => id === profileSelect.value);
        fillNew(mode);
        applyDefaults(profile?.server_config);
        suggestAssistant(mode);
        warnAboutDraft();
        askForCode();
    });
    form.addEventListener('change', askForCode);

    page.addEventListener('change', (event) => {
        event.target.closest('[data-lifecycle-form]')?.requestSubmit();
    });
    const filter = byId('models-filter');
    for (const choice of filter?.querySelectorAll('select') ?? []) {
        choice.addEventListener('change', () => filter.requestSubmit());
    }

    // --- The page follows every change: the menu of the app, a model that falls asleep, a failure… ---

    const liveParts = (root) => new Map(
        [...root.querySelectorAll('[data-live]')].map((part) => [part.dataset.live, part]),
    );

    /** The row and the rank of the button that has the focus, to give it back after an update. */
    function focusedButton() {
        const row = document.activeElement?.closest('[data-row]');
        return row && [row.dataset.row, [...row.querySelectorAll('button')].indexOf(document.activeElement)];
    }

    function restore(focused, openDetails) {
        for (const key of openDetails) {
            const details = page.querySelector(`[data-details="${CSS.escape(key)}"] details`);
            if (details) details.open = true;
        }
        select(remembered('nadir-model'), page.hasAttribute('data-open'));
        if (!focused) return;
        const row = page.querySelector(`[data-row="${CSS.escape(focused[0])}"]`);
        row?.querySelectorAll('button')[focused[1]]?.focus();
    }

    /** Replace what changed without loading the page again: the scroll and the search stay. */
    function show(fresh) {
        const [before, after] = [liveParts(page), liveParts(fresh)];
        if (before.size !== after.size) {
            globalThis.location.reload(); // The first model came, or the last one left.
            return;
        }
        const focused = focusedButton();
        const openDetails = [...page.querySelectorAll('[data-details] details[open]')]
            .map((details) => details.closest('[data-details]').dataset.details);
        for (const [name, part] of before) part.replaceChildren(...after.get(name).childNodes);
        const sheets = (root) => root.querySelector('[data-live-sheets]');
        sheets(document).replaceChildren(...sheets(fresh).childNodes);
        data = JSON.parse(fresh.getElementById('models-page-data').textContent);
        page.dataset.state = fresh.getElementById('models-page').dataset.state;
        restore(focused, openDetails);
    }

    const isBusy = () => touched || document.hidden || document.querySelector('dialog[open]');

    async function update() {
        if (isBusy()) return;
        const answer = await fetch(page.dataset.stateUrl, { cache: 'no-store' });
        if (answer.redirected) {
            globalThis.location.reload(); // The session ended.
            return;
        }
        const { state, downloads = {} } = await answer.json();
        for (const [id, done] of Object.entries(downloads)) {
            const label = page.querySelector(`[data-download="${id}"]`);
            if (label) label.textContent = done;
        }
        // While a model starts or stops, its health is only read with the page.
        if (state === page.dataset.state && !page.querySelector('[data-instance-transition]')) return;
        const html = await (await fetch(globalThis.location.href, { cache: 'no-store' })).text();
        const fresh = new DOMParser().parseFromString(html, 'text/html');
        // A sheet may have been opened, or a value typed, during the request.
        if (!isBusy() && fresh.getElementById('models-page')) show(fresh);
    }

    let updating = null;
    function check() {
        updating ??= update()
            .catch(() => {}) // Nadir-MLX restarts: the next check tells.
            .finally(() => { updating = null; });
        return updating;
    }

    setInterval(check, CHECK_MS);
    document.addEventListener('visibilitychange', check);
    globalThis.addEventListener('nadir:changed', async () => {
        await updating; // It may have read the former state.
        check();
    });

    page.addEventListener('input', (event) => {
        if (event.target.closest('[data-live]')) touched = true;
    });
    globalThis.addEventListener('pagehide', () => remember('nadir-scroll', String(list.scrollTop)));
    list.scrollTop = Number(remembered('nadir-scroll')) || 0;
    select(remembered('nadir-model'), remembered('nadir-model-open') === '1');
})();
