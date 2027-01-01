// The window of the specialized models: one loaded model under several names.
(() => {
    const byId = (id) => document.getElementById(id);
    const sheet = byId('specialized-sheet');
    const list = byId('specialized-list');
    const save = byId('specialized-save');
    const FIELDS = ['name', 'system_prompt', 'temperature', 'max_tokens', 'reasoning', 'source_language', 'target_language'];
    const LABELS = { on: 'On', off: 'Off', low: 'Low', high: 'High', max: 'Max' };
    let url = '';
    let levels = [];
    let inUse = '';
    let isElsewhere = false;
    let known = { skills: [], servers: [], isExact: false, context: null, languages: {} };

    function showError(message) {
        byId('specialized-error').textContent = message;
        byId('specialized-error').hidden = !message;
    }

    const showNone = () => { byId('specialized-none').hidden = list.childElementCount > 0; };

    const chosen = (box, kind) => [...box.querySelectorAll(`[data-${kind}-list] input:checked`)].map((choice) => choice.value);

    function showSkills(box) {
        const names = chosen(box, 'skill');
        const tokens = known.skills.filter(({ name }) => names.includes(name)).reduce((sum, skill) => sum + skill.tokens, 0);
        const size = box.querySelector('[data-skill-size]');
        const limit = known.context ? ` of the ${known.context.toLocaleString()} that this model can read` : '';
        size.hidden = !names.length;
        size.textContent = `${known.isExact ? '' : 'About '}${tokens.toLocaleString()} tokens${limit}, in each request.`;
        size.classList.toggle('text-rose-600', Boolean(known.context) && tokens >= known.context);
    }

    /** The tools of the chosen servers that can change something: nobody approves them during a request. */
    function showChanges(box) {
        const names = chosen(box, 'server');
        const changes = known.servers.filter(({ name }) => names.includes(name))
            .flatMap(({ name, changes: tools }) => tools.map((tool) => `${tool} (${name})`));
        box.querySelector('[data-changes]').hidden = !changes.length;
        const can = box.querySelector('[name=can_change]').checked;
        box.querySelector('[data-change-list]').textContent = can
            ? `Any app that uses this name can run them, and nobody approves: ${changes.join(', ')}.`
            : `Not used for now, because they can change something: ${changes.join(', ')}.`;
    }

    function addChoices(box, kind, items, names = []) {
        for (const { name, description } of items) {
            const label = document.createElement('label');
            const choice = Object.assign(document.createElement('input'), { type: 'checkbox', value: name, checked: names.includes(name) });
            label.className = 'flex items-center gap-2';
            label.title = description;
            label.append(choice, name);
            box.querySelector(`[data-${kind}-list]`).append(label);
        }
        // Those that are off stay chosen.
        box.dataset[`${kind}Others`] = JSON.stringify(names.filter((name) => !items.some((item) => item.name === name)));
    }

    const translates = () => Object.keys(known.languages).length > 0;

    /** A model made to translate has languages, in place of what a chat model reads. */
    function showKind(box) {
        for (const part of box.querySelectorAll('[data-translation]')) part.hidden = !translates();
        for (const part of box.querySelectorAll('[data-chat]')) part.hidden = translates();
    }

    function addLanguages(box) {
        for (const menu of box.querySelectorAll('[data-translation] select')) {
            menu.append(...Object.entries(known.languages).map(([code, name]) => new Option(name, code)));
        }
    }

    const allChosen = (box, kind) => [...chosen(box, kind), ...JSON.parse(box.dataset[`${kind}Others`])];

    function add(item = {}) {
        const box = byId('specialized-item').content.cloneNode(true).firstElementChild;
        const reasoning = box.querySelector('[name=reasoning]');
        reasoning.options[0].textContent = `Same as the model (${LABELS[inUse] ?? inUse})`;
        // A choice made for another kind of model stays visible.
        for (const level of new Set([...levels, item.reasoning].filter(Boolean))) {
            reasoning.append(new Option(LABELS[level] ?? level, level));
        }
        // Before the values: a menu only takes one of its choices.
        addLanguages(box);
        showKind(box);
        for (const field of FIELDS) box.querySelector(`[name=${field}]`).value = item[field] ?? '';
        box.querySelector('[name=summarize]').checked = item.summarize === true;
        box.querySelector('[name=knows_date]').checked = item.knows_date === true;
        box.querySelector('details').open = ['temperature', 'max_tokens', 'reasoning', 'summarize', 'knows_date'].some((field) => item[field] != null);
        // The summaries need the files of the model.
        box.querySelector('[data-only-here]').hidden ||= isElsewhere;
        addChoices(box, 'skill', known.skills, item.skills);
        box.querySelector('[data-skills]').hidden = !known.skills.length || translates();
        showSkills(box);
        const servers = known.servers.map((server) => ({ ...server, description: `${server.tools} tools allowed` }));
        addChoices(box, 'server', servers, item.servers);
        box.querySelector('[data-tools]').hidden = !known.servers.length || translates();
        box.querySelector('[name=can_change]').checked = item.can_change === true;
        showChanges(box);
        // A renamed model keeps its protection rules.
        box.dataset.was = item.name ?? '';
        list.append(box);
        showNone();
        return box;
    }

    const read = (box) => ({
        ...Object.fromEntries(FIELDS.map((field) => [field, box.querySelector(`[name=${field}]`).value])),
        summarize: box.querySelector('[name=summarize]').checked,
        knows_date: box.querySelector('[name=knows_date]').checked,
        skills: allChosen(box, 'skill'),
        servers: allChosen(box, 'server'),
        can_change: box.querySelector('[name=can_change]').checked,
        was: box.dataset.was,
    });

    /** The JSON of an answer, or an error that the user can read. */
    async function ask(options) {
        const answer = await fetch(url, { cache: 'no-store', ...options })
            .catch(() => { throw new Error('Nadir does not answer. Try again.'); });
        if (answer.redirected) throw new Error('You are signed out. Reload the page.');
        const result = await answer.json().catch(() => ({ error: 'Nadir-MLX did not answer as expected.' }));
        if (result.error) throw new Error(result.error);
        return result;
    }

    async function open(button) {
        url = button.dataset.specialized;
        byId('specialized-model').textContent = button.dataset.name;
        list.replaceChildren();
        showError('');
        showNone();
        // Without the saved list, a save would erase it.
        save.disabled = true;
        sheet.showModal();
        try {
            const { items, reasoning, reasoning_in_use: reasoningInUse, isElsewhere: elsewhere = false, ...choices } = await ask();
            known = choices;
            showKind(sheet);
            levels = reasoning;
            inUse = reasoningInUse;
            isElsewhere = elsewhere;
            for (const item of items) add(item);
            save.disabled = false;
        } catch (error) {
            showError(error.message);
        }
    }

    async function submit(event) {
        event.preventDefault();
        save.disabled = true;
        showError('');
        try {
            await ask({
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'X-CSRFToken': sheet.querySelector('[name=csrfmiddlewaretoken]').value,
                },
                body: JSON.stringify([...list.children].map(read)),
            });
            globalThis.location.reload();
        } catch (error) {
            showError(error.message);
            save.disabled = false;
        }
    }

    document.addEventListener('click', (event) => {
        const button = event.target.closest('button');
        if (button?.dataset.specialized) open(button);
    });
    list.addEventListener('click', (event) => {
        if (!event.target.closest('[data-remove]')) return;
        event.target.closest('fieldset').remove();
        showNone();
        byId('specialized-add').focus();
    });
    list.addEventListener('change', (event) => {
        if (event.target.closest('[data-skill-list]')) showSkills(event.target.closest('fieldset'));
        if (event.target.closest('[data-tools]')) showChanges(event.target.closest('fieldset'));
    });
    byId('specialized-add').addEventListener('click', () => add().querySelector('[name=name]').focus());
    byId('specialized-form').addEventListener('submit', submit);
})();
