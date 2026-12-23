// The Skills page: a skill added from a folder or a .zip file. Nothing else of the folder leaves the page.
(() => {
    const byId = (id) => document.getElementById(id);
    const form = byId('skill-add');

    function send(file, leftOut) {
        const files = new DataTransfer();
        files.items.add(file);
        form.elements.file.files = files.files;
        form.elements.left_out.value = JSON.stringify(leftOut);
        form.submit();
    }

    // "my-skill/scripts/run.py" gives "scripts/run.py".
    const inFolder = (file) => file.webkitRelativePath.split('/').slice(1).join('/');

    byId('skill-folder').addEventListener('change', ({ target }) => {
        const files = [...target.files];
        const skill = files.find((file) => inFolder(file) === 'SKILL.md');
        const others = files.filter((file) => file !== skill && file.name !== '.DS_Store').map(inFolder);
        byId('skill-problem').hidden = Boolean(skill);
        if (skill) send(skill, others.slice(0, 100));
        target.value = '';
    });
    byId('skill-zip').addEventListener('change', ({ target }) => {
        if (target.files.length) send(target.files[0], []);
        target.value = '';
    });
    byId('skill-choose-folder').addEventListener('click', () => byId('skill-folder').click());
    byId('skill-choose-zip').addEventListener('click', () => byId('skill-zip').click());
})();
