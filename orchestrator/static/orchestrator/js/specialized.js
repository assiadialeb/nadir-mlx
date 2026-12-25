// The window of the specialized models: one loaded model under several names.
(() => {
    const byId = (id) => document.getElementById(id);
    const sheet = byId('specialized-sheet');
    const list = byId('specialized-list');
    const save = byId('specialized-save');
    const FIELDS = ['name', 'system_prompt', 'temperature', 'max_tokens', 'reasoning'];
    const LABELS = { on: 'On', off: 'Off', low: 'Low', high: 'High', max: 'Max' };
    let url = '';
    let levels = [];
    let isElsewhere = false;
    let known = { skills: [], isExact: false, context: null };

    function showError(message) {
        byId('specialized-error').textContent = message;
        byId('specialized-error').hidden = !message;
    }

    const showNone = () => { byId('specialized-none').hidden = list.childElementCount > 0; };

    const chosen = (box) => [...box.querySelectorAll('[data-skill-list] input:checked')].map((skill) => skill.value);

    function showSkills(box) {
        const names = chosen(box);
        const tokens = known.skills.filter(({ name }) => names.includes(name)).reduce((sum, skill) => sum + skill.tokens, 0);
        const size = box.querySelector('[data-skill-size]');
        const limit = known.context ? ` of the ${known.context.toLocaleString()} that this model can read` : '';
        size.hidden = !names.length;
        size.textContent = `${known.isExact ? '' : 'About '}${tokens.toLocaleString()} tokens${limit}, in each request.`;
        size.classList.toggle('text-rose-600', Boolean(known.context) && tokens >= known.context);
    }

    function addSkills(box, names = []) {
        for (const { name, description } of known.skills) {
            const label = document.createElement('label');
            const choice = Object.assign(document.createElement('input'), { type: 'checkbox', value: name, checked: names.includes(name) });
            label.className = 'flex items-center gap-2';
            label.title = description;
            label.append(choice, name);
            box.querySelector('[data-skill-list]').append(label);
        }
        // Those that are off stay chosen.
        box.dataset.others = JSON.stringify(names.filter((name) => !known.skills.some((skill) => skill.name === name)));
        box.querySelector('[data-skills]').hidden = !known.skills.length;
        showSkills(box);
    }

    function add(item = {}) {
        const box = byId('specialized-item').content.cloneNode(true).firstElementChild;
        const reasoning = box.querySelector('[name=reasoning]');
        // A choice made for another kind of model stays visible.
        for (const level of new Set([...levels, item.reasoning].filter(Boolean))) {
            reasoning.append(new Option(LABELS[level] ?? level, level));
        }
        for (const field of FIELDS) box.querySelector(`[name=${field}]`).value = item[field] ?? '';
        box.querySelector('[name=summarize]').checked = item.summarize === true;
        box.querySelector('details').open = ['temperature', 'max_tokens', 'reasoning', 'summarize'].some((field) => item[field] != null);
        // The summaries need the files of the model.
        box.querySelector('[data-only-here]').hidden = isElsewhere;
        addSkills(box, item.skills);
        // A renamed model keeps its protection rules.
        box.dataset.was = item.name ?? '';
        list.append(box);
        showNone();
        return box;
    }

    const read = (box) => ({
        ...Object.fromEntries(FIELDS.map((field) => [field, box.querySelector(`[name=${field}]`).value])),
        summarize: box.querySelector('[name=summarize]').checked,
        skills: [...chosen(box), ...JSON.parse(box.dataset.others)],
        was: box.dataset.was,
    });

    /** The JSON of an answer, or an error that the user can read. */
    async function ask(options) {
        const answer = await fetch(url, { cache: 'no-store', ...options })
            .catch(() => { throw new Error('Nadir-MLX does not answer. Try again.'); });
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
            const { items, reasoning, isElsewhere: elsewhere = false, ...skills } = await ask();
            known = skills;
            levels = reasoning;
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
    });
    byId('specialized-add').addEventListener('click', () => add().querySelector('[name=name]').focus());
    byId('specialized-form').addEventListener('submit', submit);
})();
