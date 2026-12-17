'''
FE objects submodule: reading of Abaqus input (.inp) files.

`read_abaqus` parses an Abaqus input file into plain, label-based data (nodes, two-node beam/bar elements,
sections, constraints, springs/dashpots/point masses, nodal loads and distributed element loads). The data are
used by `beef.fe.Part.from_abaqus` to establish beef objects, and by the GUI.

Supported keywords
-------------------
* Geometry: ``*NODE``, ``*ELEMENT``, ``*NSET``, ``*ELSET`` (also ``GENERATE``), ``*PART``/``*INSTANCE``/``*ASSEMBLY``
  (instance translation and rotation), ``*INCLUDE`` (when reading from a file path)
* Elements: beams (B31, B32, B33, PIPE31, PIPE32, ... and 2D B21, B22, B23, PIPE21, PIPE22), trusses (T3D2, T3D3,
  T2D2, T2D3), SPRING1/SPRING2/SPRINGA, DASHPOT1/DASHPOT2/DASHPOTA, MASS, ROTARYI, CONN3D2/CONN2D2. Three-node
  elements are reduced to two-node elements between the end nodes.
* Sections and materials: ``*BEAM SECTION`` (RECT, CIRC, PIPE, BOX, I), ``*BEAM GENERAL SECTION`` (GENERAL and the
  shapes above), ``*SOLID SECTION`` (trusses), ``*MATERIAL``, ``*ELASTIC``, ``*DENSITY``
* Element orientation: the n1 direction of the section (second data line), the orientation node of the element
  (extra node in the connectivity) and the Abaqus default n1 = (0, 0, -1)
* Features: ``*SPRING``, ``*DASHPOT``, ``*MASS``, ``*ROTARY INERTIA`` (also with ``ORIENTATION``), connector
  elasticity and damping (``*CONNECTOR SECTION``, ``*CONNECTOR BEHAVIOR``, ``*CONNECTOR ELASTICITY``,
  ``*CONNECTOR DAMPING``), ``*ORIENTATION`` (rectangular systems)
* Connections: ``*BOUNDARY`` (also ENCASTRE, PINNED, XSYMM, ...), ``*MPC`` (BEAM, TIE, PIN, LINK), ``*TIE``
  (node-based surfaces or element sets), ``*KINEMATIC COUPLING``, ``*COUPLING`` + ``*KINEMATIC``, ``*RIGID BODY``,
  constrained connector components (BEAM, WELD, JOIN, ALIGN, REVOLUTE, HINGE, SLOT, TRANSLATOR, ...)
* Loads: ``*CLOAD``, ``*DLOAD`` (GRAV, PX, PY, PZ)

beef constraints make DOFs equal. Connections between coincident nodes are therefore exact. Rigid connections
of all DOFs between nodes at different positions (rigid beam MPCs, rigid bodies, kinematic couplings, BEAM/WELD
connectors) are modelled with stiff beam elements ("rigid links"), since equal DOFs would not give the rigid
offset. Everything that cannot be represented is reported in the warnings.
'''

import os
import re
from collections import OrderedDict

import numpy as np

__all__ = ['read_abaqus']

BEAM3D = {'B31', 'B31H', 'B32', 'B32H', 'B33', 'B33H', 'B31OS', 'B31OSH', 'B32OS', 'B32OSH',
          'PIPE31', 'PIPE31H', 'PIPE32', 'PIPE32H'}
BEAM2D = {'B21', 'B21H', 'B22', 'B22H', 'B23', 'B23H', 'PIPE21', 'PIPE21H', 'PIPE22', 'PIPE22H'}
TRUSS3D = {'T3D2', 'T3D2H', 'T3D3', 'T3D3H'}
TRUSS2D = {'T2D2', 'T2D2H', 'T2D3', 'T2D3H'}
SPRINGS = {'SPRING1', 'SPRING2', 'SPRINGA'}
DASHPOTS = {'DASHPOT1', 'DASHPOT2', 'DASHPOTA'}
CONNECTORS = {'CONN3D2', 'CONN2D2'}
POINTS = {'MASS', 'ROTARYI'}
THREE_NODE = {'B32', 'B32H', 'B32OS', 'B32OSH', 'PIPE32', 'PIPE32H', 'B22', 'B22H', 'PIPE22', 'PIPE22H',
              'T3D3', 'T3D3H', 'T2D3', 'T2D3H'}

# keywords that carry nothing beef uses (not reported as unsupported)
QUIET = {'HEADING', 'PREPRINT', 'PART', 'END PART', 'ASSEMBLY', 'END ASSEMBLY', 'INSTANCE', 'END INSTANCE',
         'END STEP', 'OUTPUT', 'NODE OUTPUT', 'ELEMENT OUTPUT', 'ENERGY OUTPUT', 'CONTACT OUTPUT',
         'NODE PRINT', 'EL PRINT', 'NODE FILE', 'EL FILE', 'RESTART', 'MONITOR', 'PHYSICAL CONSTANTS',
         'FILE FORMAT', 'DIAGNOSTICS', 'CONTROLS', 'SECTION POINTS', 'PLASTIC', 'DAMPING', 'EXPANSION',
         'TRANSVERSE SHEAR STIFFNESS', 'STATIC', 'FREQUENCY', 'DYNAMIC', 'BUCKLE', 'MODAL DYNAMIC',
         'CONNECTOR BEHAVIOR', 'CONNECTOR ELASTICITY', 'CONNECTOR DAMPING', 'NORMAL', 'SURFACE',
         'KINEMATIC', 'MATERIAL', 'ELASTIC', 'DENSITY', 'NSET', 'ELSET', 'NODE', 'ELEMENT', 'ORIENTATION',
         'STEP', 'CLOAD', 'DLOAD', 'BOUNDARY', 'MPC', 'TIE', 'COUPLING', 'KINEMATIC COUPLING', 'RIGID BODY',
         'BEAM SECTION', 'BEAM GENERAL SECTION', 'SOLID SECTION', 'CONNECTOR SECTION', 'SPRING', 'DASHPOT',
         'MASS', 'ROTARY INERTIA', 'INCLUDE', 'AMPLITUDE', 'INITIAL CONDITIONS', 'SYSTEM', 'MODAL DAMPING',
         'RAYLEIGH', 'GLOBAL DAMPING', 'END'}

SYMMETRY = {'ENCASTRE': [1, 2, 3, 4, 5, 6], 'PINNED': [1, 2, 3], 'XSYMM': [1, 5, 6], 'YSYMM': [2, 4, 6],
            'ZSYMM': [3, 4, 5], 'XASYMM': [2, 3, 4], 'YASYMM': [1, 3, 5], 'ZASYMM': [1, 2, 6]}

# constrained components (1-3 translations, 4-6 rotations) of basic and assembled connection types
CONNECTOR_CONSTRAINED = {
    'BEAM': {1, 2, 3, 4, 5, 6}, 'WELD': {1, 2, 3, 4, 5, 6}, 'JOIN': {1, 2, 3}, 'ALIGN': {4, 5, 6},
    'REVOLUTE': {5, 6}, 'HINGE': {1, 2, 3, 5, 6}, 'SLOT': {2, 3}, 'TRANSLATOR': {2, 3, 4, 5, 6},
    'CARTESIAN': set(), 'CARDAN': set(), 'ROTATION': set(), 'EULER': set(), 'BUSHING': set(),
    'PROJECTION CARTESIAN': set(), 'PROJECTION FLEXION-TORSION': set(), 'FLEXION-TORSION': set(),
    'AXIAL': set(), 'RADIAL-THRUST': set(), 'UJOINT': {1, 2, 3, 5}, 'UNIVERSAL': {5},
    'CYLINDRICAL': {2, 3, 5, 6}, 'PLANAR': {3, 4, 5}}


class _Kw:
    '''A keyword with its parameters and data lines.'''
    def __init__(self, name, params, line_no):
        self.name, self.params, self.line_no, self.data = name, params, line_no, []

    def get(self, key, default=None):
        return self.params.get(key, default)


def _parse_keyword(line, line_no):
    parts = [p.strip() for p in line[1:].split(',')]
    name = re.sub(r'\s+', ' ', parts[0]).upper()
    params = {}
    for p in parts[1:]:
        if not p:
            continue
        if '=' in p:
            k, v = p.split('=', 1)
            params[re.sub(r'\s+', ' ', k.strip()).upper()] = v.strip().strip('"')
        else:
            params[re.sub(r'\s+', ' ', p).upper()] = True
    return _Kw(name, params, line_no)


def _split_data(line):
    items = [s.strip() for s in line.split(',')]
    while items and items[-1] == '':
        items.pop()
    return items


def _tokenize(text, base_dir, warnings, depth=0):
    '''Text -> list of keywords with data lines (comments removed, *INCLUDE resolved, continuation lines joined).'''
    kws, cur, pending = [], None, None
    for i, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith('**'):
            continue
        if line.startswith('*'):
            if pending is not None and cur is not None:
                cur.data.append(_split_data(pending))
            pending = None
            kw = _parse_keyword(line, i)
            if kw.name == 'INCLUDE':
                inp = kw.get('INPUT')
                if base_dir is None or not inp:
                    warnings.append(f'*INCLUDE, INPUT={inp} (line {i}) not read: the included file is not available here.')
                elif depth > 10:
                    warnings.append(f'*INCLUDE nesting too deep at line {i}.')
                else:
                    path = inp if os.path.isabs(inp) else os.path.join(base_dir, inp)
                    try:
                        with open(path, 'r', errors='replace') as f:
                            kws += _tokenize(f.read(), os.path.dirname(path), warnings, depth + 1)
                    except OSError as exc:
                        warnings.append(f'*INCLUDE {inp} could not be read: {exc}')
                cur = None
                continue
            cur = kw
            kws.append(cur)
            continue
        if cur is None:
            continue
        # a data line ending with a comma continues on the next line (element connectivity, sets)
        pending = line if pending is None else pending + line
        if pending.endswith(',') and cur.name in ('ELEMENT',):
            continue
        cur.data.append(_split_data(pending))
        pending = None
    if pending is not None and cur is not None:
        cur.data.append(_split_data(pending))
    return kws


def _floats(items, n=None, default=0.0):
    out = []
    for s in items:
        try:
            out.append(float(s) if s != '' else default)
        except ValueError:
            out.append(default)
    if n is not None:
        out = (out + [default] * n)[:n]
    return out


def _is_int(s):
    return re.fullmatch(r'[+-]?\d+', str(s).strip()) is not None


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else None


def _rotation_matrix(axis, angle_deg):
    a = _unit(axis)
    if a is None or angle_deg == 0:
        return np.eye(3)
    t = np.radians(angle_deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


# ------------------------------------------------------------------ containers
class _Scope:
    '''Model data of a part (or of the model itself, for flat input files), with local labels and set names.'''
    def __init__(self, name):
        self.name = name
        self.nodes = OrderedDict()      # label -> xyz
        self.elements = OrderedDict()   # label -> (type, [node tokens])
        self.nsets, self.elsets = {}, {}
        self.defs = []                  # element property definitions (sections, springs, ...) as keywords
        self.orientations = {}
        self.surfaces = {}


class _Instance:
    def __init__(self, name, part, offset_n, offset_e, R, tvec):
        self.name, self.part = name, part
        self.offset_n, self.offset_e = offset_n, offset_e
        self.R, self.t = R, tvec


def read_abaqus(path=None, text=None, rigid_factor=100.0):
    '''
    Read an Abaqus input file into plain, label-based model data.

    Arguments
    ----------
    path : str, optional
        path to the .inp file (``*INCLUDE`` files are read relative to it)
    text : str, optional
        content of the input file (alternative to `path`; ``*INCLUDE`` is then not resolved)
    rigid_factor : 100.0, optional
        stiffness of the rigid links (stiff beam elements for rigid connections between nodes at different
        positions), relative to the stiffest section of the model

    Returns
    -------
    model : dict
        ``domain`` ('2d' or '3d'), ``nodes`` ({label: [x, y, z]}), ``elements`` (list of dicts with ``label``,
        ``n1``, ``n2``, ``etype`` ('beam'/'bar') and ``section``), ``sections`` ({name: dict of `Section`
        arguments}), ``constraints`` (list of dicts with ``name``, ``masters``, ``slaves`` (None: to ground) and
        ``dofs``), ``features`` (list of dicts with ``type`` ('k', 'c' or 'm'), ``nodes``, ``dofs`` and either
        ``value`` or ``matrix``), ``forces`` (list of dicts with ``name``, ``nodes``, ``dof``, ``amp``, ``step``),
        ``element_loads`` (list of dicts with ``name``, ``elements`` (None: all), ``option`` ('gravity' or
        'value'), ``value`` (load per length for 'value'), ``g``, ``direction``, ``step``), ``analysis`` (first
        step procedure, or None) and ``warnings`` (list of str).
    '''
    if text is None:
        if path is None:
            raise ValueError('Give either path or text.')
        with open(path, 'r', errors='replace') as f:
            text = f.read()
    base_dir = os.path.dirname(os.path.abspath(path)) if path is not None else None
    reader = _Reader(text, base_dir)
    reader.rigid_factor = float(rigid_factor)
    return reader.run()


class _Reader:
    def __init__(self, text, base_dir):
        self.warnings = []
        self.kws = _tokenize(text, base_dir, self.warnings)
        self.parts = {}
        self.root = _Scope(None)        # flat model / assembly level
        self.instances = OrderedDict()
        self.materials = {}
        self.behaviors = {}
        self.steps = []
        self.model_kws = []             # keywords that refer to global labels/sets (loads, BCs, constraints)
        self.unsupported = {}
        self.analysis = None

    def warn(self, msg):
        if msg not in self.warnings:
            self.warnings.append(msg)

    # ---------------------------------------------------------------- pass 1: sort keywords into scopes
    def run(self):
        scope, in_assembly, inst_kw, step = self.root, False, None, None
        material, behavior, last_coupling = None, None, None
        for kw in self.kws:
            n = kw.name
            if n == 'PART':
                scope = self.parts.setdefault(kw.get('NAME', 'PART'), _Scope(kw.get('NAME', 'PART')))
            elif n == 'END PART':
                scope = self.root
            elif n == 'ASSEMBLY':
                in_assembly, scope = True, self.root
            elif n == 'END ASSEMBLY':
                in_assembly = False
            elif n == 'INSTANCE':
                inst_kw = kw
                if kw.get('PART') is None:      # instance with its own geometry (rare)
                    self.warn(f"*INSTANCE {kw.get('NAME')} without PART= is not supported.")
                else:
                    self.instances[kw.get('NAME')] = kw
                    scope = self.root
            elif n == 'END INSTANCE':
                inst_kw = None
            elif n == 'STEP':
                step = kw.get('NAME') or f'Step-{len(self.steps) + 1}'
                self.steps.append(step)
            elif n == 'END STEP':
                step = None
            elif n in ('STATIC', 'FREQUENCY', 'BUCKLE', 'DYNAMIC') and self.analysis is None:
                self.analysis = self._procedure(kw)
            elif n == 'NODE':
                self._nodes(scope, kw)
            elif n == 'ELEMENT':
                self._elements(scope, kw)
            elif n in ('NSET', 'ELSET'):
                self._set(scope, kw)
            elif n == 'SURFACE':
                scope.surfaces[kw.get('NAME', '').upper()] = kw
            elif n == 'ORIENTATION':
                scope.orientations[kw.get('NAME', '').upper()] = kw
            elif n in ('BEAM SECTION', 'BEAM GENERAL SECTION', 'SOLID SECTION', 'CONNECTOR SECTION',
                       'SPRING', 'DASHPOT', 'MASS', 'ROTARY INERTIA'):
                scope.defs.append(kw)
            elif n == 'MATERIAL':
                material = self.materials.setdefault(kw.get('NAME', '').upper(), {})
                behavior = None
            elif n == 'ELASTIC' and material is not None:
                if kw.get('TYPE', 'ISOTROPIC').upper() != 'ISOTROPIC':
                    self.warn(f"*ELASTIC, TYPE={kw.get('TYPE')} is not supported (only isotropic).")
                if kw.data:
                    v = _floats(kw.data[0], 2, None)
                    material['E'] = v[0]
                    material['poisson'] = v[1] if v[1] is not None else 0.3
            elif n == 'DENSITY' and material is not None:
                if kw.data:
                    material['rho'] = _floats(kw.data[0], 1)[0]
            elif n == 'CONNECTOR BEHAVIOR':
                behavior = self.behaviors.setdefault(kw.get('NAME', '').upper(), {'k': {}, 'c': {}, 'rigid': set()})
                material = None
            elif n in ('CONNECTOR ELASTICITY', 'CONNECTOR DAMPING'):
                self._connector_behavior(kw, behavior, scope)
            elif n in ('CLOAD', 'DLOAD', 'BOUNDARY', 'MPC', 'TIE', 'KINEMATIC COUPLING', 'RIGID BODY'):
                kw.step = step
                self.model_kws.append(kw)
            elif n == 'COUPLING':
                last_coupling = kw
                kw.coupling_type = None
                self.model_kws.append(kw)
            elif n in ('KINEMATIC', 'DISTRIBUTING'):
                if last_coupling is not None:
                    last_coupling.coupling_type = n
                    last_coupling.kin_data = kw.data
            elif n not in QUIET:
                self.unsupported[n] = self.unsupported.get(n, 0) + 1

            if n == 'INSTANCE' and kw.get('PART') is not None:
                kw.inst_data = kw.data          # translation / rotation lines

        if self.unsupported:
            self.warn('Keywords not used: ' + ', '.join(f'*{k}' for k in sorted(self.unsupported)) + '.')
        return self._build()

    def _procedure(self, kw):
        nl = str(kw.get('NLGEOM', 'NO')).upper() in ('YES', 'TRUE')
        if kw.name == 'STATIC':
            return {'kind': 'static' if nl else 'lin_static'}
        if kw.name == 'FREQUENCY':
            n_modes = int(_floats(kw.data[0], 1)[0]) if kw.data and kw.data[0] and kw.data[0][0] else None
            return {'kind': 'eig', 'n_modes': n_modes}
        if kw.name == 'BUCKLE':
            return {'kind': 'buckling'}
        return {'kind': 'dynamic' if nl else 'lin_dynamic'}

    def _nodes(self, scope, kw):
        if kw.get('SYSTEM') not in (None, 'R'):
            self.warn(f"*NODE, SYSTEM={kw.get('SYSTEM')} (line {kw.line_no}) is not supported; coordinates read as rectangular.")
        labels = []
        for d in kw.data:
            if not d or not _is_int(d[0]):
                continue
            lab = int(d[0])
            scope.nodes[lab] = np.array(_floats(d[1:4], 3))
            labels.append(lab)
        if kw.get('NSET'):
            scope.nsets.setdefault(kw.get('NSET').upper(), []).extend(labels)

    def _elements(self, scope, kw):
        etype = str(kw.get('TYPE', '')).upper()
        labels = []
        for d in kw.data:
            if not d or not _is_int(d[0]):
                continue
            lab = int(d[0])
            scope.elements[lab] = (etype, [s for s in d[1:] if s != ''])
            labels.append(lab)
        if kw.get('ELSET'):
            scope.elsets.setdefault(kw.get('ELSET').upper(), []).extend(labels)

    def _set(self, scope, kw):
        is_n = kw.name == 'NSET'
        name = str(kw.get(kw.name, '')).upper()
        inst = kw.get('INSTANCE')
        items = []
        for d in kw.data:
            if kw.get('GENERATE'):
                a = _floats(d, 3, 1)
                items += [int(x) for x in range(int(a[0]), int(a[1]) + 1, max(1, int(a[2])))]
            else:
                items += [s for s in d if s != '']
        if inst:            # set of an instance, defined at assembly level: tokens refer to that instance
            items = [f'{inst}.{x}' for x in items]
        target = scope.nsets if is_n else scope.elsets
        target.setdefault(name, []).extend(items)

    def _connector_behavior(self, kw, behavior, scope):
        if behavior is None:
            self.warn(f'*{kw.name} (line {kw.line_no}) outside *CONNECTOR BEHAVIOR is not supported.')
            return
        key = 'k' if kw.name == 'CONNECTOR ELASTICITY' else 'c'
        comp = kw.get('COMPONENT')
        if comp is None:
            self.warn(f'*{kw.name} without COMPONENT= (coupled behavior, line {kw.line_no}) is not supported.')
            return
        comp = int(comp)
        if key == 'k' and kw.get('RIGID'):
            behavior['rigid'].add(comp)
            return
        if kw.get('NONLINEAR') or (kw.data and len(kw.data) > 1):
            self.warn(f'Nonlinear *{kw.name} (line {kw.line_no}): only the first value is used, as a linear coefficient.')
        if kw.data and kw.data[0]:
            behavior[key][comp] = _floats(kw.data[0], 1)[0]

    # ---------------------------------------------------------------- pass 2: flatten
    def _build(self):
        nodes, elems = OrderedDict(), OrderedDict()     # global label -> xyz ; global label -> (type, [global nodes])
        self.scope_of = {}                              # instance name (upper) -> (_Instance, _Scope)
        self.global_nsets, self.global_elsets = {}, {}
        defs = []                                       # (keyword, scope, instance)

        # label offsets: instances get disjoint label ranges if there are several (or assembly-level nodes)
        n_inst = len(self.instances)
        max_n = max([max(p.nodes, default=0) for p in self.parts.values()] + [max(self.root.nodes, default=0), 0])
        max_e = max([max(p.elements, default=0) for p in self.parts.values()] + [max(self.root.elements, default=0), 0])
        need_offset = n_inst > 1 or (n_inst == 1 and (self.root.nodes or self.root.elements))
        step_n = 10 ** len(str(max_n)) if need_offset else 0
        step_e = 10 ** len(str(max_e)) if need_offset else 0

        for i, (iname, ikw) in enumerate(self.instances.items()):
            part = self.parts.get(str(ikw.get('PART')))
            if part is None:
                self.warn(f"*INSTANCE {iname}: part {ikw.get('PART')} not found.")
                continue
            R, t = np.eye(3), np.zeros(3)
            data = getattr(ikw, 'inst_data', [])
            if len(data) >= 1:
                t = np.array(_floats(data[0], 3))
            if len(data) >= 2:
                r = _floats(data[1], 7)
                R = _rotation_matrix(np.array(r[3:6]) - np.array(r[0:3]), r[6])
                # rotation about an axis through point a: x' = a + R (x - a), applied after the translation
                t = np.array(r[0:3]) + R @ (t - np.array(r[0:3]))
            inst = _Instance(iname, part, (i + 1) * step_n if need_offset else 0,
                             (i + 1) * step_e if need_offset else 0, R, t)
            self.scope_of[iname.upper()] = (inst, part)
            for lab, x in part.nodes.items():
                nodes[lab + inst.offset_n] = inst.R @ x + inst.t
            for lab, (et, ns) in part.elements.items():
                elems[lab + inst.offset_e] = (et, [self._node_local(s, inst, part) for s in ns], inst)
            for k, v in part.nsets.items():
                self.global_nsets[f'{iname.upper()}.{k}'] = ('part', inst, part, v)
            for k, v in part.elsets.items():
                self.global_elsets[f'{iname.upper()}.{k}'] = ('part', inst, part, v)
            defs += [(d, part, inst) for d in part.defs]

        # flat model / assembly level
        for lab, x in self.root.nodes.items():
            if lab in nodes:
                self.warn(f'Node label {lab} defined twice.')
            nodes[lab] = x
        self.nodes = nodes
        for lab, (et, ns) in self.root.elements.items():
            elems[lab] = (et, [self._resolve_node_token(s) for s in ns], None)
        for k, v in self.root.nsets.items():
            self.global_nsets[k] = ('root', None, self.root, v)
        for k, v in self.root.elsets.items():
            self.global_elsets[k] = ('root', None, self.root, v)
        defs += [(d, self.root, None) for d in self.root.defs]
        self.elems = elems

        return self._assemble_model(defs)

    def _node_local(self, token, inst, part):
        if _is_int(token):
            return int(token) + inst.offset_n
        return None

    # resolution of node / element references ------------------------------------------------
    def _resolve_node_token(self, tok):
        '''Single node reference at assembly level: label or instance.label -> global label.'''
        tok = str(tok).strip()
        if _is_int(tok):
            return int(tok)
        if '.' in tok:
            iname, lab = tok.rsplit('.', 1)
            if _is_int(lab) and iname.upper() in self.scope_of:
                return int(lab) + self.scope_of[iname.upper()][0].offset_n
        return None

    def nodes_of(self, tok, scope=None, inst=None, _depth=0):
        '''Node reference (label, instance.label or set name) -> list of global node labels.'''
        tok = str(tok).strip()
        if inst is not None:          # inside a part
            if _is_int(tok):
                return [int(tok) + inst.offset_n]
            key = f'{inst.name.upper()}.{tok.upper()}'
        else:
            single = self._resolve_node_token(tok)
            if single is not None:
                return [single]
            key = tok.upper()
        entry = self.global_nsets.get(key)
        if entry is None:
            if inst is None and key in self.root.surfaces:
                return self._surface_nodes(key)
            self.warn(f'Node set {tok} not found.')
            return []
        _, e_inst, e_scope, items = entry
        out = []
        for x in items:
            if _depth > 20:
                break
            out += self.nodes_of(x, e_scope, e_inst, _depth + 1)
        return out

    def elements_of(self, tok, inst=None, _depth=0):
        tok = str(tok).strip()
        if inst is not None:
            if _is_int(tok):
                return [int(tok) + inst.offset_e]
            key = f'{inst.name.upper()}.{tok.upper()}'
        else:
            if _is_int(tok):
                return [int(tok)]
            if '.' in tok:
                iname, lab = tok.rsplit('.', 1)
                if _is_int(lab) and iname.upper() in self.scope_of:
                    return [int(lab) + self.scope_of[iname.upper()][0].offset_e]
            key = tok.upper()
        entry = self.global_elsets.get(key)
        if entry is None:
            self.warn(f'Element set {tok} not found.')
            return []
        _, e_inst, _, items = entry
        out = []
        for x in items:
            if _depth > 20:
                break
            out += self.elements_of(x, e_inst, _depth + 1)
        return out

    def _surface_nodes(self, name):
        kw = self.root.surfaces[name]
        out = []
        for d in kw.data:
            if not d:
                continue
            if str(kw.get('TYPE', 'ELEMENT')).upper() == 'NODE':
                out += self.nodes_of(d[0])
            else:       # element-based surface: nodes of the elements of the set
                for el in self.elements_of(d[0]):
                    if el in self.elems:
                        out += [n for n in self.elems[el][1] if n is not None]
        return list(dict.fromkeys(out))

    def _orientation(self, name, scope, inst):
        '''Rotation matrix (rows: local axes in global coordinates) of a named *ORIENTATION, or None.'''
        if not name:
            return None
        kw = scope.orientations.get(str(name).upper()) or self.root.orientations.get(str(name).upper())
        if kw is None:
            self.warn(f'*ORIENTATION {name} not found; global directions used.')
            return None
        if str(kw.get('SYSTEM', 'RECTANGULAR')).upper() != 'RECTANGULAR':
            self.warn(f"*ORIENTATION {name}: SYSTEM={kw.get('SYSTEM')} is not supported; global directions used.")
            return None
        if not kw.data:
            return None
        if str(kw.get('DEFINITION', 'COORDINATES')).upper() == 'NODES':
            labs = [self.nodes_of(s, scope, inst) for s in kw.data[0][:3]]
            pts = [self.nodes[l[0]] if l and l[0] in self.nodes else np.zeros(3) for l in labs]
            a, b = pts[0], pts[1]
            c = pts[2] if len(pts) > 2 else np.zeros(3)
            Rg = np.eye(3)      # node coordinates are already global
        else:
            v = _floats(kw.data[0], 9)
            a, b, c = np.array(v[0:3]), np.array(v[3:6]), np.array(v[6:9])
            Rg = inst.R if inst is not None else np.eye(3)
        x = _unit(a - c)
        z = _unit(np.cross(x, b - c)) if x is not None else None
        if x is None or z is None:
            self.warn(f'*ORIENTATION {name}: degenerate definition; global directions used.')
            return None
        y = np.cross(z, x)
        R = np.vstack([x, y, z])
        if len(kw.data) > 1 and kw.data[1] and kw.data[1][0]:
            ax, ang = _floats(kw.data[1], 2)
            ax = int(ax)
            if ang and 1 <= ax <= 3:
                R = _rotation_matrix(R[ax - 1], ang) @ R.T
                R = R.T
        return R @ Rg.T

    # ---------------------------------------------------------------- pass 3: model data
    def _assemble_model(self, defs):
        types = {et for (et, _, _) in self.elems.values()}
        is2 = bool(types & (BEAM2D | TRUSS2D | {'CONN2D2'})) and not (types & (BEAM3D | TRUSS3D | {'CONN3D2'}))
        self.is2 = is2
        self.ndof = 3 if is2 else 6
        unsupported = sorted(t for t in types if t not in BEAM3D | BEAM2D | TRUSS3D | TRUSS2D | SPRINGS
                             | DASHPOTS | CONNECTORS | POINTS)
        if unsupported:
            cnt = {t: sum(1 for v in self.elems.values() if v[0] == t) for t in unsupported}
            self.warn('Element types not supported (skipped): ' + ', '.join(f'{t} ({n})' for t, n in cnt.items()) + '.')

        self.elements, self.sections, self.features = [], OrderedDict(), []
        self.constraint_pairs = []      # (master, slave, frozenset of beef dofs, name)
        self.ground = {}                # node -> set of beef dofs
        self.links = []                 # (master, slave, name) rigid links
        self.forces, self.element_loads = [], []

        el_section = {}                 # element label -> (section key, n1 or None)
        sec_props = {}                  # section key -> property dict
        self._mass_elements = []        # (element label, node, mass) for gravity
        self._sec_cache = {}
        for kw, scope, inst in defs:
            self._element_def(kw, scope, inst, el_section, sec_props)

        self._line_elements(el_section, sec_props)
        for kw in self.model_kws:
            self._model_kw(kw)

        self._rigid_links()
        return self._finish()

    def _el_labels(self, kw, inst):
        es = kw.get('ELSET')
        if es is None:
            self.warn(f'*{kw.name} (line {kw.line_no}) without ELSET= skipped.')
            return []
        return [e for e in self.elements_of(es, inst) if e in self.elems]

    def _material(self, name):
        m = self.materials.get(str(name or '').upper())
        if m is None:
            self.warn(f'Material {name} not found; E = 0 and rho = 0 used.')
            return {'E': 0.0, 'poisson': 0.3, 'rho': 0.0}
        if 'E' not in m:
            self.warn(f'Material {name} has no *ELASTIC; E = 0 used.')
        return {'E': m.get('E', 0.0), 'poisson': m.get('poisson', 0.3), 'rho': m.get('rho', 0.0)}

    def _element_def(self, kw, scope, inst, el_section, sec_props):
        labels = self._el_labels(kw, inst)
        if not labels:
            return
        n = kw.name
        if n in ('BEAM SECTION', 'BEAM GENERAL SECTION', 'SOLID SECTION'):
            cache = self._sec_cache.get(id(kw))        # instances of a part share its sections
            if cache is None:
                props, n1 = self._section_props(kw)
                k = str(kw.get('ELSET'))
                while k in sec_props:
                    k += '_'
                sec_props[k] = props
                cache = self._sec_cache[id(kw)] = (k, n1)
            k, n1 = cache
            if n1 is not None and inst is not None:
                n1 = inst.R @ n1
            for e in labels:
                el_section[e] = (k, n1)
        elif n in ('SPRING', 'DASHPOT'):
            self._spring_def(kw, labels, scope, inst)
        elif n == 'MASS':
            m = _floats(kw.data[0], 1)[0] if kw.data else 0.0
            for e in labels:
                et, ns, _ = self.elems[e]
                if et != 'MASS' or not ns or ns[0] is None:
                    continue
                self.features.append({'type': 'm', 'nodes': [ns[0]], 'dofs': [0, 1] if self.is2 else [0, 1, 2],
                                      'value': m, 'name': f'mass {e}'})
                self._mass_elements.append((e, ns[0], m))
        elif n == 'ROTARY INERTIA':
            v = _floats(kw.data[0], 6) if kw.data else [0.0] * 6
            I = np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])
            R = self._orientation(kw.get('ORIENTATION'), scope, inst)
            if R is not None:
                I = R.T @ I @ R
            elif inst is not None:
                I = inst.R @ I @ inst.R.T
            for e in labels:
                et, ns, _ = self.elems[e]
                if et != 'ROTARYI' or not ns or ns[0] is None:
                    continue
                if self.is2:
                    self.features.append({'type': 'm', 'nodes': [ns[0]], 'dofs': [2], 'value': I[2, 2], 'name': f'rotary inertia {e}'})
                elif np.allclose(I, np.diag(np.diag(I))):
                    for d in range(3):
                        if I[d, d]:
                            self.features.append({'type': 'm', 'nodes': [ns[0]], 'dofs': [3 + d], 'value': I[d, d],
                                                  'name': f'rotary inertia {e}'})
                else:
                    self.features.append({'type': 'm', 'nodes': [ns[0]], 'dofs': [3, 4, 5], 'matrix': I,
                                          'name': f'rotary inertia {e}'})
        elif n == 'CONNECTOR SECTION':
            self._connector_def(kw, labels, scope, inst)

    # sections -------------------------------------------------------------------------------
    def _section_props(self, kw):
        n = kw.name
        if n == 'SOLID SECTION':
            mat = self._material(kw.get('MATERIAL'))
            A = _floats(kw.data[0], 1, 1.0)[0] if kw.data and kw.data[0] else 1.0
            I = A ** 2 / (4 * np.pi)       # bending stiffness of a solid circle with the same area
            return dict(E=mat['E'], rho=mat['rho'], poisson=mat['poisson'], A=A, I_y=I, I_z=I, J=2 * I,
                        truss=True), None
        shape = str(kw.get('SECTION', 'GENERAL' if n == 'BEAM GENERAL SECTION' else '')).upper()
        dims = _floats(kw.data[0]) if kw.data else []
        n1 = None
        if len(kw.data) > 1 and kw.data[1] and any(s != '' for s in kw.data[1][:3]):
            n1 = np.array(_floats(kw.data[1], 3))
        if n == 'BEAM SECTION':
            mat = self._material(kw.get('MATERIAL'))
            E, rho, nu = mat['E'], mat['rho'], mat['poisson']
            if kw.get('POISSON') not in (None, True):
                nu = float(kw.get('POISSON'))
            G = None
        else:       # general section: E, G on the third data line, density as parameter
            E, G = (_floats(kw.data[2], 2) if len(kw.data) > 2 else [0.0, 0.0])
            rho = float(kw.get('DENSITY')) if kw.get('DENSITY') not in (None, True) else 0.0
            nu = E / (2 * G) - 1 if G else 0.3
            if not E:
                self.warn(f'*BEAM GENERAL SECTION, ELSET={kw.get("ELSET")}: no E, G line; E = 0 used.')
        if shape == 'GENERAL':
            A, I11, I12, I22, J = _floats(dims, 5)
            if I12:
                self.warn(f'Section {kw.get("ELSET")}: I12 = {I12:g} ignored (beef uses principal axes).')
            props = dict(A=A, I_y=I11, I_z=I22, J=J)
        else:
            props = _shape_props(shape, dims)
            if props is None:
                self.warn(f'Section {kw.get("ELSET")}: SECTION={shape} is not supported; placeholder properties '
                          '(A = 1, I = J = 1e-3) used.')
                props = dict(A=1.0, I_y=1e-3, I_z=1e-3, J=1e-3)
        props.update(E=E, rho=rho, poisson=nu)
        if G:
            props['G'] = G
        return props, n1

    def _line_elements(self, el_section, sec_props):
        default_n1 = np.array([0.0, 0.0, -1.0])
        variants = {}       # (section key, rounded e2) -> section name
        n_parallel = n_nosec = n_mid = n_truss = 0
        for lab, (et, ns, inst) in self.elems.items():
            if et not in BEAM3D | BEAM2D | TRUSS3D | TRUSS2D:
                continue
            nn = 3 if et in THREE_NODE else 2
            ends = [ns[0], ns[nn - 1]] if len(ns) >= nn else None
            if ends is None or None in ends or any(x not in self.nodes for x in ends):
                self.warn(f'Element {lab}: missing nodes; skipped.')
                continue
            if nn == 3:
                n_mid += 1
            if lab not in el_section:
                n_nosec += 1
                key, n1 = '_nosection', None
                if key not in sec_props:
                    sec_props[key] = dict(E=0.0, rho=0.0, poisson=0.3, A=1.0, I_y=1e-3, I_z=1e-3, J=1e-3)
            else:
                key, n1 = el_section[lab]
            props = sec_props[key]
            truss = et in TRUSS3D | TRUSS2D or props.get('truss')
            e2 = None
            if not self.is2:
                x1, x2 = self.nodes[ends[0]], self.nodes[ends[1]]
                t = _unit(x2 - x1)
                if len(ns) > nn and ns[nn] is not None and ns[nn] in self.nodes:      # orientation node
                    n1 = self.nodes[ns[nn]] - x1
                if n1 is None:
                    n1 = default_n1
                if t is not None and np.linalg.norm(np.cross(t, _unit(n1))) < 1e-3:
                    if lab in el_section and el_section[lab][1] is not None:
                        self.warn(f'Element {lab}: n1 is parallel to the element; (-1, 0, 0) used.')
                    else:
                        n_parallel += 1
                    n1 = np.array([-1.0, 0.0, 0.0])
                # beef takes e2 as the approximate local y axis and projects it on the cross-section plane,
                # like Abaqus does with the approximate n1 direction
                e2 = np.round(_unit(n1), 6) + 0.0
            vk = (key, tuple(e2) if e2 is not None else None)
            name = variants.get(vk)
            if name is None:
                base = key
                count = sum(1 for k in variants if k[0] == key)
                name = base if count == 0 else f'{base}_{count + 1}'
                variants[vk] = name
                p = {k: v for k, v in props.items() if k != 'truss'}
                p['e2'] = [float(v) for v in e2] if e2 is not None else None
                self.sections[name] = p
            if truss:
                n_truss += 1
            # beef's 'bar' element only serves geometric stiffness extraction; trusses become beam elements
            self.elements.append({'label': lab, 'n1': ends[0], 'n2': ends[1], 'etype': 'beam', 'section': name})
        if n_parallel:
            self.warn(f'{n_parallel} element(s) along the global Z axis without n1: the Abaqus default n1 = (0, 0, -1) '
                      'is parallel to them, so n1 = (-1, 0, 0) was used. Check their orientation.')
        if n_nosec:
            self.warn(f'{n_nosec} line element(s) without a section: placeholder section "_nosection" used.')
        if n_mid:
            self.warn(f'{n_mid} three-node element(s) reduced to two-node elements between the end nodes '
                      '(mid nodes dropped).')
        if n_truss:
            self.warn(f'{n_truss} truss element(s) modelled as beam elements with the bending stiffness of a solid '
                      'circular section of the same area (I = A^2/(4 pi)).')

    # springs, dashpots, connectors -------------------------------------------------------------
    def _dof(self, d):
        '''Abaqus DOF number (1-6) -> beef DOF index, or None (not in the domain).'''
        d = int(d)
        if self.is2:
            return {1: 0, 2: 1, 6: 2}.get(d)
        return d - 1 if 1 <= d <= 6 else None

    def _dofvec(self, d, R=None):
        '''Direction in the DOF space of a node for Abaqus DOF/component d (optionally in a local system R).'''
        v = np.zeros(self.ndof)
        d = int(d)
        if R is not None and not self.is2:
            grp = 0 if d <= 3 else 3
            v[grp:grp + 3] = R[(d - 1) % 3]
            return v
        ix = self._dof(d)
        if ix is None:
            return None
        v[ix] = 1.0
        return v

    def _add_two_point(self, ftype, value, a, va, b, vb, name):
        '''Add a spring/dashpot of strength value acting on direction va at node a and vb at node b
        (b None: to ground). Simple cases become plain features, others a full matrix.'''
        if not value or va is None or (b is not None and vb is None):
            return
        if b is None:
            nz = np.flatnonzero(np.abs(va) > 1e-12)
            if len(nz) == 1 and abs(va[nz[0]] - 1) < 1e-12:
                self.features.append({'type': ftype, 'nodes': [a], 'dofs': [int(nz[0])], 'value': value, 'name': name})
                return
            dofs = list(nz)
            v = va[dofs]
            self.features.append({'type': ftype, 'nodes': [a], 'dofs': [int(x) for x in dofs],
                                  'matrix': value * np.outer(v, v), 'name': name})
            return
        nz = sorted(set(np.flatnonzero(np.abs(va) > 1e-12)) | set(np.flatnonzero(np.abs(vb) > 1e-12)))
        if len(nz) == 1 and np.allclose(va, vb) and abs(va[nz[0]] - 1) < 1e-12:
            self.features.append({'type': ftype, 'nodes': [a, b], 'dofs': [int(nz[0])], 'value': value, 'name': name})
            return
        w = np.hstack([va[nz], -vb[nz]])
        self.features.append({'type': ftype, 'nodes': [a, b], 'dofs': [int(x) for x in nz],
                              'matrix': value * np.outer(w, w), 'name': name})

    def _spring_def(self, kw, labels, scope, inst):
        ftype = 'k' if kw.name == 'SPRING' else 'c'
        if kw.get('NONLINEAR'):
            self.warn(f'Nonlinear *{kw.name}, ELSET={kw.get("ELSET")}: only the first value is used, as a linear coefficient.')
        R = self._orientation(kw.get('ORIENTATION'), scope, inst)
        for e in labels:
            et, ns, _ = self.elems[e]
            if et not in SPRINGS | DASHPOTS:
                continue
            kind = et[-1]       # '1', '2' or 'A'
            if kind == 'A':
                val = _floats(kw.data[0] if kw.data else [], 1)[0]
                if len(kw.data) > 1 and kw.data[0] == []:
                    val = _floats(kw.data[1], 1)[0]
                if len(ns) < 2 or None in ns[:2]:
                    continue
                d = _unit(self.nodes[ns[1]] - self.nodes[ns[0]])
                if d is None:
                    self.warn(f'{et} element {e}: coincident nodes; skipped.')
                    continue
                v = np.zeros(self.ndof)
                v[:2 if self.is2 else 3] = d[:2 if self.is2 else 3]
                self._add_two_point(ftype, val, ns[0], v, ns[1], v, f'{et.lower()} {e}')
                continue
            if len(kw.data) < 2:
                self.warn(f'*{kw.name}, ELSET={kw.get("ELSET")}: missing DOF or value line.')
                return
            dofs = [int(x) for x in _floats(kw.data[0]) if x]
            val = _floats(kw.data[1], 1)[0]
            if kind == '1':
                va = self._dofvec(dofs[0], R) if dofs else None
                self._add_two_point(ftype, val, ns[0], va, None, None, f'{et.lower()} {e}')
            else:
                if len(ns) < 2 or len(dofs) < 1:
                    continue
                d2 = dofs[1] if len(dofs) > 1 else dofs[0]
                self._add_two_point(ftype, val, ns[0], self._dofvec(dofs[0], R), ns[1], self._dofvec(d2, R),
                                    f'{et.lower()} {e}')

    def _connector_def(self, kw, labels, scope, inst):
        if not kw.data or not kw.data[0]:
            return
        ctypes = [re.sub(r'\s+', ' ', s).upper() for s in kw.data[0] if s]
        constrained = set()
        for c in ctypes:
            if c not in CONNECTOR_CONSTRAINED:
                self.warn(f'Connector type {c} (ELSET={kw.get("ELSET")}) is not supported; treated as unconstrained.')
                continue
            constrained |= CONNECTOR_CONSTRAINED[c]
        beh = self.behaviors.get(str(kw.get('BEHAVIOR', '')).upper(), {'k': {}, 'c': {}, 'rigid': set()})
        constrained |= beh['rigid']
        R = None
        if len(kw.data) > 1 and kw.data[1] and kw.data[1][0]:
            R = self._orientation(kw.data[1][0], scope, inst)
            if R is not None and np.allclose(R, np.eye(3), atol=1e-9):
                R = None
        for e in labels:
            et, ns, _ = self.elems[e]
            if et not in CONNECTORS or not ns or ns[0] is None:
                continue
            a = ns[0]
            b = ns[1] if len(ns) > 1 else None
            name = f'connector {e}'
            if constrained:
                self._connect(a, b, constrained, name, R)
            for key in ('k', 'c'):
                for comp, val in beh[key].items():
                    if comp in constrained:
                        continue
                    va = self._dofvec(comp, R)
                    self._add_two_point(key, val, a, va, b, va if b is not None else None, name)

    def _connect(self, a, b, comps, name, R=None):
        '''Constrain Abaqus components comps (1-6) of node a to node b (or to ground if b is None).'''
        full_t, full_r = {1, 2, 3} <= comps, {4, 5, 6} <= comps
        partial = ({1, 2, 3} & comps) not in (set(), {1, 2, 3}) or ({4, 5, 6} & comps) not in (set(), {4, 5, 6})
        if R is not None and partial:
            self.warn(f'{name}: constrained components in a local orientation are applied in global directions.')
        dofs = {self._dof(c) for c in comps} - {None}
        if b is None:
            self.ground.setdefault(a, set()).update(dofs)
            return
        if a == b or not dofs:
            return
        xa, xb = self.nodes.get(a), self.nodes.get(b)
        coincident = xa is not None and xb is not None and np.linalg.norm(xa - xb) < self._tol()
        if not coincident and full_t and full_r:
            self.links.append((a, b, name))
            return
        if not coincident and (full_t or {1, 2, 3} & comps):
            self.warn(f'{name}: translations of nodes {a} and {b} at different positions are made equal '
                      '(beef constraints have no rigid offset).')
        self.constraint_pairs.append((a, b, frozenset(dofs), name))

    def _tol(self):
        if not hasattr(self, '_tol_val'):
            X = np.array(list(self.nodes.values())) if self.nodes else np.zeros((1, 3))
            size = float(np.max(np.ptp(X, axis=0))) if len(X) > 1 else 1.0
            self._tol_val = 1e-6 * max(size, 1e-12)
        return self._tol_val

    # loads, boundary conditions, constraints ---------------------------------------------------
    def _model_kw(self, kw):
        n = kw.name
        if n == 'BOUNDARY':
            self._boundary(kw)
        elif n == 'CLOAD':
            self._cload(kw)
        elif n == 'DLOAD':
            self._dload(kw)
        elif n == 'MPC':
            for d in kw.data:
                if len(d) < 3:
                    continue
                typ = d[0].upper()
                comps = {'BEAM': {1, 2, 3, 4, 5, 6}, 'TIE': {1, 2, 3, 4, 5, 6}, 'PIN': {1, 2, 3},
                         'LINK': {1, 2, 3}}.get(typ)
                if comps is None:
                    self.warn(f'*MPC type {typ} (line {kw.line_no}) is not supported.')
                    continue
                if typ == 'LINK':
                    self.warn('*MPC LINK (constant distance) modelled as equal translations.')
                slaves, masters = self.nodes_of(d[1]), self.nodes_of(d[2])
                if len(masters) == 1:
                    masters = masters * len(slaves)
                for s, m in zip(slaves, masters):
                    self._connect(m, s, comps, f'MPC {typ}')
        elif n == 'TIE':
            self._tie(kw)
        elif n == 'KINEMATIC COUPLING':
            ref = self.nodes_of(kw.get('REF NODE', ''))
            if not ref:
                return
            for d in kw.data:
                if not d:
                    continue
                c = [int(x) for x in _floats(d[1:3]) if x]
                comps = set(range(c[0], (c[1] if len(c) > 1 else c[0]) + 1)) if c else {1, 2, 3, 4, 5, 6}
                for s in self.nodes_of(d[0]):
                    self._connect(ref[0], s, comps, 'kinematic coupling')
        elif n == 'COUPLING':
            ref = self.nodes_of(kw.get('REF NODE', ''))
            if getattr(kw, 'coupling_type', None) != 'KINEMATIC':
                self.warn(f"*COUPLING {kw.get('CONSTRAINT NAME', '')}: only *KINEMATIC coupling is supported.")
                return
            if not ref:
                return
            surf = str(kw.get('SURFACE', '')).upper()
            nodes = self._surface_nodes(surf) if surf in self.root.surfaces else self.nodes_of(surf)
            comps = set()
            for d in getattr(kw, 'kin_data', []) or [[]]:
                c = [int(x) for x in _floats(d[0:2]) if x] if d else []
                comps |= set(range(c[0], (c[1] if len(c) > 1 else c[0]) + 1)) if c else {1, 2, 3, 4, 5, 6}
            for s in nodes:
                self._connect(ref[0], s, comps, 'coupling')
        elif n == 'RIGID BODY':
            ref = self.nodes_of(kw.get('REF NODE', ''))
            if not ref:
                self.warn('*RIGID BODY without REF NODE skipped.')
                return
            nodes = []
            if kw.get('TIE NSET'):
                nodes += self.nodes_of(kw.get('TIE NSET'))
            if kw.get('PIN NSET'):
                for s in self.nodes_of(kw.get('PIN NSET')):
                    self._connect(ref[0], s, {1, 2, 3}, 'rigid body (pin)')
            if kw.get('ELSET'):
                for e in self.elements_of(kw.get('ELSET')):
                    if e in self.elems:
                        nodes += [x for x in self.elems[e][1] if x is not None]
                        self._rigid_elements = getattr(self, '_rigid_elements', set()) | {e}
                self.warn('*RIGID BODY, ELSET=: the elements of the rigid body are kept as flexible elements, '
                          'tied rigidly to the reference node.')
            for s in dict.fromkeys(nodes):
                self._connect(ref[0], s, {1, 2, 3, 4, 5, 6}, 'rigid body')

    def _boundary(self, kw):
        if str(kw.get('TYPE', 'DISPLACEMENT')).upper() != 'DISPLACEMENT':
            self.warn(f"*BOUNDARY, TYPE={kw.get('TYPE')} (line {kw.line_no}) is not supported.")
            return
        for d in kw.data:
            if len(d) < 2:
                continue
            nodes = self.nodes_of(d[0])
            if d[1].upper() in SYMMETRY:
                comps = SYMMETRY[d[1].upper()]
            else:
                v = _floats(d[1:4], 3, None)
                first = int(v[0]) if v[0] is not None else None
                if first is None:
                    continue
                last = int(v[1]) if v[1] is not None else first
                if v[2] not in (None, 0.0):
                    self.warn(f'*BOUNDARY with prescribed value {v[2]:g} (line {kw.line_no}) is not supported '
                              '(beef constraints are homogeneous); skipped.')
                    continue
                comps = list(range(first, last + 1))
            dofs = {self._dof(c) for c in comps} - {None}
            for nd in nodes:
                self.ground.setdefault(nd, set()).update(dofs)

    def _cload(self, kw):
        if kw.get('AMPLITUDE'):
            self.warn(f"*CLOAD, AMPLITUDE={kw.get('AMPLITUDE')}: the amplitude is ignored (constant load).")
        for d in kw.data:
            if len(d) < 3:
                continue
            dof = self._dof(_floats(d[1:2], 1)[0])
            amp = _floats(d[2:3], 1)[0]
            if dof is None or not amp:
                continue
            self.forces.append({'name': f'CLOAD {d[0]} dof {int(_floats(d[1:2])[0])}', 'nodes': self.nodes_of(d[0]),
                                'dof': dof, 'amp': amp, 'step': kw.step})

    def _dload(self, kw):
        if kw.get('AMPLITUDE'):
            self.warn(f"*DLOAD, AMPLITUDE={kw.get('AMPLITUDE')}: the amplitude is ignored (constant load).")
        for d in kw.data:
            if len(d) < 3:
                continue
            target, typ = d[0], d[1].upper()
            mag = _floats(d[2:3], 1)[0]
            els = None if target == '' else self.elements_of(target)
            if typ == 'GRAV':
                direction = _floats(d[3:6], 3)
                if not any(direction):
                    self.warn(f'*DLOAD GRAV (line {kw.line_no}) without direction skipped.')
                    continue
                self.element_loads.append({'name': f'gravity{" " + target if target else ""}', 'elements': els,
                                           'option': 'gravity', 'g': mag, 'direction': direction, 'step': kw.step})
                dvec = _unit(direction)
                for e, nd, m in self._mass_elements:        # gravity also acts on point masses
                    if els is None or e in els:
                        for i in range(2 if self.is2 else 3):
                            if dvec[i]:
                                self.forces.append({'name': f'gravity on mass {e}', 'nodes': [nd], 'dof': i,
                                                    'amp': float(m * mag * dvec[i]), 'step': kw.step})
            elif typ in ('PX', 'PY', 'PZ'):
                direction = [0.0, 0.0, 0.0]
                direction['XYZ'.index(typ[1])] = 1.0
                self.element_loads.append({'name': f'{typ}{" " + target if target else ""}', 'elements': els,
                                           'option': 'value', 'value': mag, 'direction': direction, 'step': kw.step})
            else:
                self.warn(f'*DLOAD type {typ} is not supported (only GRAV, PX, PY, PZ).')

    def _tie(self, kw):
        if not kw.data or len(kw.data[0]) < 2:
            return
        s_name, m_name = kw.data[0][0].upper(), kw.data[0][1].upper()

        def surf_nodes(nm):
            if nm in self.root.surfaces:
                return self._surface_nodes(nm)
            return self.nodes_of(nm)
        slaves, masters = surf_nodes(s_name), surf_nodes(m_name)
        if not slaves or not masters:
            return
        tol = kw.get('POSITION TOLERANCE')
        tol = float(tol) if tol not in (None, True) else None
        comps = {1, 2, 3} if kw.get('NO ROTATION') else {1, 2, 3, 4, 5, 6}
        M = np.array([self.nodes[m] for m in masters])
        far = 0
        for s in slaves:
            dist = np.linalg.norm(M - self.nodes[s], axis=1)
            j = int(np.argmin(dist))
            if masters[j] == s:
                continue
            if tol is not None and dist[j] > tol:
                far += 1
                continue
            if dist[j] > self._tol() and tol is None:
                far += 1
                continue
            self._connect(masters[j], s, comps, f"tie {kw.get('NAME', '')}")
        if far:
            self.warn(f"*TIE {kw.get('NAME', '')}: {far} slave node(s) without a coincident master node "
                      '(beef ties nodes pairwise); not tied.')

    def _rigid_links(self):
        '''Stiff beam elements for rigid connections between nodes at different positions.'''
        if not self.links:
            return
        props = [p for p in self.sections.values()]
        EA = max([p['E'] * p['A'] for p in props if np.isfinite(p['A'])] + [0.0]) or 1e10
        EI = max([p['E'] * max(p['I_y'], p['I_z']) for p in props] + [0.0]) or 1e8
        GJ = EI
        f = self.rigid_factor
        E = 1.0
        # a small mass per length keeps the mass matrix invertible when a node is only reached by rigid links
        m = 1e-6 * max([p['rho'] * p['A'] for p in props if np.isfinite(p['A'])] + [0.0]) or 1e-6
        sec = dict(E=E, rho=0.0, m=m, poisson=0.3, A=f * EA, I_y=f * EI, I_z=f * EI, J=f * GJ * 2.6, e2=None)
        self.sections['rigid_link'] = sec
        lab = max([e['label'] for e in self.elements] + list(self.elems) + [0]) + 1
        for a, b, name in self.links:
            self.elements.append({'label': lab, 'n1': a, 'n2': b, 'etype': 'beam', 'section': 'rigid_link'})
            lab += 1
        self.warn(f'{len(self.links)} rigid connection(s) between nodes at different positions modelled as stiff '
                  f'beam elements (section "rigid_link", {f:g} x the stiffest section, mass per length {m:.3g}).')

    def _finish(self):
        used = {e[k] for e in self.elements for k in ('n1', 'n2')}
        dropped = [n for n in self.nodes if n not in used]
        nodes = OrderedDict((n, list(map(float, self.nodes[n]))) for n in self.nodes if n in used)

        def ok(ns, what):
            bad = [n for n in ns if n not in used]
            if bad:
                orphan_refs.setdefault(what, set()).update(bad)
            return not bad
        orphan_refs = {}

        # constraints: ground (grouped by DOF set) and node-to-node (deduplicated, grouped by DOF set)
        constraints = []
        full = frozenset(range(self.ndof))
        by_dofs = OrderedDict()
        for nd, dofs in self.ground.items():
            if dofs and ok([nd], 'boundary conditions'):
                by_dofs.setdefault(frozenset(dofs), []).append(nd)
        for i, (dofs, ns) in enumerate(by_dofs.items(), 1):
            constraints.append({'name': f'boundary {i}', 'masters': sorted(ns), 'slaves': None,
                                'dofs': 'all' if dofs == full else sorted(dofs)})
        merged = OrderedDict()      # (node a, node b) -> [master, slave, dofs, name]
        for m, s, dofs, name in self.constraint_pairs:
            if not ok([m, s], 'constraints'):
                continue
            key = (min(m, s), max(m, s))
            if key in merged:
                merged[key][2] = merged[key][2] | dofs
            else:
                merged[key] = [m, s, dofs, name]
        pairs = OrderedDict()
        for m, s, dofs, name in merged.values():
            pairs.setdefault((frozenset(dofs), name.split(' ')[0]), []).append((m, s))
        for (dofs, nm), ps in pairs.items():
            constraints.append({'name': nm, 'masters': [p[0] for p in ps], 'slaves': [p[1] for p in ps],
                                'dofs': 'all' if dofs == full else sorted(dofs)})

        features = [f for f in self.features if ok(f['nodes'], 'springs/dashpots/masses')]
        forces = [f for f in self.forces if f['nodes'] and ok(f['nodes'], 'loads')]
        el_labels = {e['label'] for e in self.elements}
        for el in self.element_loads:
            if el['elements'] is not None:
                el['elements'] = [e for e in el['elements'] if e in el_labels]
        element_loads = [el for el in self.element_loads if el['elements'] is None or el['elements']]

        if dropped:
            self.warn(f'{len(dropped)} node(s) not connected to any beam/truss element dropped (beef nodes get '
                      'their DOFs from the elements).')
        for what, ns in orphan_refs.items():
            ns = sorted(ns)
            self.warn(f'{what.capitalize()} on {len(ns)} node(s) without elements skipped (e.g. node {ns[0]}).')
        if len(set(f['step'] for f in forces) | set(e['step'] for e in element_loads)) > 1:
            self.warn('Loads from several steps are all included (step names are in the load names).')

        return {'domain': '2d' if self.is2 else '3d', 'nodes': nodes, 'elements': self.elements,
                'sections': dict(self.sections), 'constraints': constraints, 'features': features,
                'forces': forces, 'element_loads': element_loads, 'analysis': self.analysis,
                'warnings': self.warnings}

    rigid_factor = 100.0


def _shape_props(shape, d):
    '''Area, second moments of area (about the local 1 and 2 axes) and torsion constant of Abaqus section shapes.'''
    if shape == 'RECT':
        a, b = (d + [0, 0])[:2]                 # a along local 1, b along local 2
        A = a * b
        lo, hi = min(a, b), max(a, b)
        J = hi * lo ** 3 * (1 / 3 - 0.21 * lo / hi * (1 - lo ** 4 / (12 * hi ** 4))) if hi > 0 else 0.0
        return dict(A=A, I_y=a * b ** 3 / 12, I_z=b * a ** 3 / 12, J=J)
    if shape == 'CIRC':
        r = d[0] if d else 0.0
        return dict(A=np.pi * r ** 2, I_y=np.pi * r ** 4 / 4, I_z=np.pi * r ** 4 / 4, J=np.pi * r ** 4 / 2)
    if shape in ('PIPE', 'THICK PIPE'):
        r, t = (d + [0, 0])[:2]
        ri = max(r - t, 0.0)
        I = np.pi / 4 * (r ** 4 - ri ** 4)
        return dict(A=np.pi * (r ** 2 - ri ** 2), I_y=I, I_z=I, J=2 * I)
    if shape == 'BOX':
        a, b, t1, t2, t3, t4 = (d + [0] * 6)[:6]
        ai, bi = a - t1 - t3, b - t2 - t4
        A = a * b - ai * bi
        I1 = (a * b ** 3 - ai * bi ** 3) / 12
        I2 = (b * a ** 3 - bi * ai ** 3) / 12
        am, bm = a - (t1 + t3) / 2, b - (t2 + t4) / 2       # centre line (Bredt)
        s = (bm / t1 if t1 else 0) + (am / t2 if t2 else 0) + (bm / t3 if t3 else 0) + (am / t4 if t4 else 0)
        J = 4 * (am * bm) ** 2 / s if s else 0.0
        return dict(A=A, I_y=I1, I_z=I2, J=J)
    if shape == 'I':
        l, h, b1, b2, t1, t2, t3 = (d + [0] * 7)[:7]
        hw = h - t1 - t2
        parts = [(b1 * t1, t1 / 2, b1, t1), (b2 * t2, h - t2 / 2, b2, t2), (hw * t3, t1 + hw / 2, t3, hw)]
        A = sum(p[0] for p in parts)
        if A <= 0:
            return None
        yc = sum(p[0] * p[1] for p in parts) / A
        I1 = sum(p[2] * p[3] ** 3 / 12 + p[0] * (p[1] - yc) ** 2 for p in parts)
        I2 = (t1 * b1 ** 3 + t2 * b2 ** 3 + hw * t3 ** 3) / 12
        J = (b1 * t1 ** 3 + b2 * t2 ** 3 + hw * t3 ** 3) / 3
        return dict(A=A, I_y=I1, I_z=I2, J=J)
    return None
