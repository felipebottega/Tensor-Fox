(() => {
    function init() {
        const menu = document.querySelector('.wy-menu-vertical');
        if (!menu || menu.classList.contains('tfx-tree')) return;
        let counter = 0;

        // Use a separate state for each documentation version and browser tab.
        const options = window.DOCUMENTATION_OPTIONS || {};
        const root = new URL(options.URL_ROOT ||
            document.documentElement.dataset.url_root || './', document.baseURI);
        const storageKey = `tfx-sidebar:${root.pathname}`;
        const isHome = options.pagename === 'index' ||
            location.pathname === root.pathname ||
            location.pathname === new URL('index.html', root).pathname;
        let state = Object.create(null);
        try {
            if (isHome) {
                sessionStorage.removeItem(storageKey);
            } else {
                const saved = JSON.parse(sessionStorage.getItem(storageKey) || '{}');
                if (saved && typeof saved === 'object') Object.assign(state, saved);
            }
        } catch (_) {
            // Navigation still works when browser storage is unavailable.
        }

        function saveState() {
            try {
                sessionStorage.setItem(storageKey, JSON.stringify(state));
            } catch (_) {}
        }

        function linkKey(link) {
            const url = new URL(link.getAttribute('href'), document.baseURI);
            return `item:${url.pathname.replace(/\/index\.html$/, '/')} ${url.hash}`;
        }

        function toggleFor(list, label, group, key) {
            const button = document.createElement('button');
            button.type = 'button';
            button.className = group ? 'tfx-group-toggle' : 'tfx-item-toggle';
            const icon = document.createElement('span');
            icon.className = 'tfx-toggle-icon';
            icon.setAttribute('aria-hidden', 'true');
            button.append(icon);
            if (group) button.append(document.createTextNode(label));
            if (!list.id) list.id = `tfx-nav-${++counter}`;
            button.setAttribute('aria-controls', list.id);
            list.classList.add('tfx-branch');
            function setOpen(open) {
                list.classList.toggle('tfx-open', open);
                button.setAttribute('aria-expanded', String(open));
                button.setAttribute('aria-label', `${open ? 'Collapse' : 'Expand'} ${label}`);
                icon.textContent = open ? '−' : '+';
            }
            setOpen(state[key] === true);
            button.addEventListener('click', event => {
                event.stopPropagation();
                const open = button.getAttribute('aria-expanded') !== 'true';
                setOpen(open);
                state[key] = open;
                saveState();
            });
            return button;
        }

        // Sphinx emits each toctree caption followed by its list.
        for (const caption of menu.querySelectorAll('p.caption')) {
            const list = caption.nextElementSibling;
            if (!list || list.tagName !== 'UL') continue;
            const label = caption.textContent.trim();
            caption.replaceChildren(toggleFor(list, label, true, `group:${label}`));
        }
        // Keep links navigable, with a separate disclosure button to the left.
        for (const item of menu.querySelectorAll('li')) {
            const list = Array.from(item.children).find(node => node.tagName === 'UL');
            const link = Array.from(item.children).find(node => node.tagName === 'A');
            if (!list || !link || !list.children.length) continue;
            const label = link.textContent.trim();
            item.classList.add('tfx-parent');
            item.insertBefore(toggleFor(list, label, false, linkKey(link)), link);
        }
        menu.classList.add('tfx-tree');
    }
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
