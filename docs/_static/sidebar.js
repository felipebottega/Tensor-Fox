(() => {
    function init() {
        const menu = document.querySelector('.wy-menu-vertical');
        if (!menu || menu.classList.contains('tfx-tree')) return;

        // The home link is stable across the documentation, including subdirectories.
        const homeLink = document.querySelector('.wy-side-nav-search > a');
        const contentRoot = document.documentElement.getAttribute('data-content_root') ||
            document.getElementById('documentation_options')?.getAttribute('data-url_root') || './';
        const home = new URL(homeLink?.getAttribute('href') || contentRoot, document.baseURI);
        const pagePath = url => url.pathname.replace(/\/index\.html$/, '/');
        const homePath = pagePath(home);
        const currentPath = () => pagePath(new URL(location.href));
        const isHome = () => currentPath() === homePath;
        const storageKey = `tfx-sidebar:v2:${homePath}`;
        const branches = [];
        const links = [];
        let state = Object.create(null);
        let lastPage = null;
        let counter = 0;

        function readState() {
            state = Object.create(null);
            lastPage = null;
            try {
                const saved = JSON.parse(sessionStorage.getItem(storageKey) || 'null');
                if (saved && saved.branches && typeof saved.branches === 'object') {
                    for (const [key, value] of Object.entries(saved.branches)) {
                        if (typeof value === 'boolean') state[key] = value;
                    }
                    lastPage = saved.page;
                }
            } catch (_) {
                // A blocked or unavailable session storage must not break navigation.
            }
        }

        function saveState() {
            lastPage = currentPath();
            try {
                sessionStorage.setItem(storageKey, JSON.stringify({page: lastPage, branches: state}));
            } catch (_) {}
        }

        function targetOf(link) {
            const url = new URL(link.getAttribute('href'), document.baseURI);
            let hash = url.hash;
            try { hash = decodeURIComponent(hash); } catch (_) {}
            return {path: pagePath(url), hash};
        }

        // Keep the theme's mobile menu and responsive tables. Disable only its
        // competing tree-state handlers, which rewrite .current and scroll the menu.
        const theme = window.SphinxRtdTheme?.Navigation;
        if (theme) {
            const oldReset = theme.reset;
            if (window.jQuery && typeof oldReset === 'function') {
                window.jQuery(window).off('hashchange', oldReset);
            }
            theme.reset = () => {};
            theme.toggleCurrent = () => {};
            theme.hashChange = () => {};
        }

        function makeBranch(list, label, group, key) {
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
            const branch = {key, list, button, setOpen(open) {
                list.classList.toggle('tfx-open', open);
                button.setAttribute('aria-expanded', String(open));
                button.setAttribute('aria-label', `${open ? 'Collapse' : 'Expand'} ${label}`);
                icon.textContent = open ? '−' : '+';
            }};
            branches.push(branch);
            button.addEventListener('click', event => {
                event.stopPropagation();
                const open = button.getAttribute('aria-expanded') !== 'true';
                state[key] = open;
                branch.setOpen(open);
                saveState();
            });
            return branch;
        }

        function directChild(element, tag) {
            return Array.from(element.children).find(child => child.tagName === tag);
        }

        function visit(list, prefix, ancestors) {
            for (const item of Array.from(list.children)) {
                if (item.tagName !== 'LI') continue;
                const link = directChild(item, 'A');
                const childList = directChild(item, 'UL');
                if (!link) continue;
                const target = targetOf(link);
                const key = JSON.stringify([prefix, target.path, target.hash]);
                let branch = null;
                if (childList && childList.children.length) {
                    item.classList.add('tfx-parent');
                    branch = makeBranch(childList, link.textContent.trim(), false, key);
                    item.insertBefore(branch.button, link);
                }
                const path = branch ? [...ancestors, branch] : ancestors;
                links.push({link, item, target, path});
                // Preserve state before following a link. Opening a parent title
                // also opens that page's sections, not unrelated branches.
                link.addEventListener('click', event => {
                    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button !== 0) return;
                    if (branch) {
                        state[branch.key] = true;
                        branch.setOpen(true);
                    }
                    saveState();
                });
                if (branch) visit(childList, key, path);
            }
        }

        const processed = new Set();
        for (const caption of menu.querySelectorAll('p.caption')) {
            const list = caption.nextElementSibling;
            if (!list || list.tagName !== 'UL') continue;
            const label = caption.textContent.trim();
            const key = `group:${label}`;
            const branch = makeBranch(list, label, true, key);
            caption.replaceChildren(branch.button);
            processed.add(list);
            visit(list, key, [branch]);
        }
        // Also support an uncategorized toctree, without duplicating nested lists.
        for (const list of menu.querySelectorAll('ul')) {
            if (!processed.has(list) && !list.parentElement.closest('ul')) {
                visit(list, 'root', []);
            }
        }

        function activeLink() {
            if (isHome()) return null;
            const current = targetOf({getAttribute: () => location.href});
            const matches = links.filter(entry => entry.target.path === current.path);
            return matches.find(entry => entry.target.hash === current.hash) ||
                matches.find(entry => !entry.target.hash) || matches[0] || null;
        }

        function highlight(active) {
            for (const element of menu.querySelectorAll('.current')) {
                element.classList.remove('current');
                if (element.tagName === 'A' || element.tagName === 'LI' || element.tagName === 'UL') {
                    element.removeAttribute('aria-expanded');
                }
            }
            for (const entry of links) {
                entry.link.removeAttribute('aria-current');
                entry.link.removeAttribute('aria-expanded');
            }
            if (!active) return;
            active.link.classList.add('current');
            active.link.setAttribute('aria-current', active.target.hash ? 'location' : 'page');
            for (let item = active.item; item && menu.contains(item); item = item.parentElement) {
                if (item.tagName === 'LI' || item.tagName === 'UL') item.classList.add('current');
            }
        }

        function restore() {
            readState();
            if (isHome()) {
                state = Object.create(null);
            }
            const active = activeLink();
            // New destinations reveal their own path, while a reload keeps all
            // explicit choices (including a manually closed active branch).
            if (active && lastPage !== currentPath()) {
                for (const branch of active.path) state[branch.key] = true;
            }
            for (const branch of branches) branch.setOpen(state[branch.key] === true);
            highlight(active);
            saveState();
        }

        menu.classList.add('tfx-tree');
        restore();
        window.addEventListener('hashchange', () => {
            if (isHome()) return;
            const active = activeLink();
            if (active) {
                for (const branch of active.path) {
                    state[branch.key] = true;
                    branch.setOpen(true);
                }
            }
            highlight(active);
            saveState();
        });
        // Browser back/forward can restore the old DOM without running init again.
        window.addEventListener('pageshow', event => {
            if (event.persisted) restore();
        });
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
