// The form of the Benchmarks page: what is tested decides which fields show.
(() => {
    const form = document.getElementById('benchmark-form');
    const fields = form.elements;
    const lengths = [...form.querySelectorAll('[name="categories"]')];
    const presets = [...form.querySelectorAll('[name="preset"]')];
    const chosenLengths = () => lengths.filter((box) => box.checked).map((box) => box.value).join(',');
    const levels = () => fields.concurrency.value.split(',').map((level) => level.trim()).filter(Boolean);

    const showFields = () => {
        const kind = fields.benchmark_kind.value;
        const isEndpoint = fields.target_type.value === 'ENDPOINT';
        const shown = {
            speed: kind === 'PERF' || kind === 'COMPLETE',
            quality: kind === 'QUALITY' || kind === 'COMPLETE',
            conversation: kind === 'CONVERSATION',
            instance: !isEndpoint,
            endpoint: isEndpoint,
        };
        for (const block of document.querySelectorAll('[data-for]')) block.hidden = !shown[block.dataset.for];
        fields.instance_id.required = !isEndpoint;
    };

    // The preset with the current settings, if any, is the chosen one.
    const showPreset = () => {
        for (const preset of presets) {
            preset.checked = preset.dataset.categories === chosenLengths()
                && preset.dataset.concurrency === levels().join(',')
                && preset.dataset.requests === fields.num_requests.value;
        }
        const count = Math.max(1, chosenLengths().split(',').filter(Boolean).length) * levels().length;
        document.getElementById('test-count').textContent =
            `${count} ${count === 1 ? 'test' : 'tests'} of ${fields.num_requests.value || 0} requests`;
    };

    const applyPreset = ({ categories, concurrency, requests }) => {
        for (const box of lengths) box.checked = categories.split(',').includes(box.value);
        fields.concurrency.value = concurrency;
        fields.num_requests.value = requests;
    };

    form.addEventListener('input', ({ target }) => {
        if (target.name === 'preset') applyPreset(target.dataset);
        showFields();
        showPreset();
    });
    // A wrong value in a closed section would block the form without a word.
    form.addEventListener('invalid', () => { document.getElementById('customize').open = true; }, true);
    showFields();
    showPreset();
})();
