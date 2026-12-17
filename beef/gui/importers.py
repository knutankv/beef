"""Import of models from other programs (.inp files) into GUI models.

* Abaqus input files are read with ``beef.fe.read_abaqus`` (nodes, beam/truss elements, sections with orientation,
  boundary conditions, connections, springs/dashpots/masses, nodal and distributed loads).
* NovaFrame input files are read with ``beef.fe.Part.from_novaframe`` (geometry only).

The format is detected from the content of the file.
"""
import os
import re
import tempfile

from .examples import FORMAT
from .session import UserError

PLACEHOLDER_SECTION = {'name': 'generic', 'E': 210e9, 'rho': 7850, 'A': 0.01, 'I_y': 1e-4, 'I_z': 1e-4, 'J': 1e-4,
                       'poisson': 0.3, 'm': '', 'G': '', 'kappa': 1, 'shear': False, 'massform': 'euler', 'e2': ''}


def detect_format(text):
    if re.search(r'^\s*\*\s*(NODE|ELEMENT|PART|HEADING)\b', text, re.I | re.M):
        return 'abaqus'
    if re.search(r'^\s*(NODEINS|ELEMINS)\b', text, re.I | re.M):
        return 'novaframe'
    raise UserError('Unknown .inp format: expected an Abaqus input file (*NODE, *ELEMENT, ...) or a NovaFrame file '
                    '(NODEINS, ELEMINS).')


def import_inp(text, name='imported model'):
    fmt = detect_format(text)
    return from_abaqus(text, name) if fmt == 'abaqus' else from_novaframe(text, name)


# ------------------------------------------------------------------ helpers
def _num(v):
    v = float(v)
    return int(v) if v.is_integer() and abs(v) < 1e15 else v


def _ranges(labels):
    """[1, 2, 3, 5] -> '1-3,5' (sorted; for node/element lists where the order does not matter)."""
    labels = sorted(set(int(x) for x in labels))
    out, i = [], 0
    while i < len(labels):
        j = i
        while j + 1 < len(labels) and labels[j + 1] == labels[j] + 1:
            j += 1
        out.append(str(labels[i]) if j == i else (f'{labels[i]},{labels[j]}' if j == i + 1 else f'{labels[i]}-{labels[j]}'))
        i = j + 1
    return ','.join(out)


def _dofs(d):
    return 'all' if d == 'all' else ','.join(str(int(x)) for x in d)


def _vec(v, n):
    return ' '.join(repr(_num(x)) for x in list(v)[:n])


# ------------------------------------------------------------------ Abaqus
def from_abaqus(text, name='Abaqus model'):
    """GUI model from the text of an Abaqus input file. Import warnings are printed (job log) and kept in
    the ``notes`` field of the model."""
    from beef import fe
    try:
        d = fe.read_abaqus(text=text)
    except Exception as exc:
        raise UserError(f'Could not read the Abaqus file: {type(exc).__name__}: {exc}')
    for w in d['warnings']:
        print('Warning:', w)
    if not d['elements']:
        raise UserError('No supported beam or truss elements found in the Abaqus file. '
                        + ' '.join(d['warnings']))

    is2 = d['domain'] == '2d'
    nodes = [{'label': int(lab), 'x': _num(x[0]), 'y': _num(x[1]), 'z': 0 if is2 else _num(x[2])}
             for lab, x in d['nodes'].items()]
    elements = [{'label': int(e['label']), 'n1': int(e['n1']), 'n2': int(e['n2']), 'section': e['section'],
                 'etype': e['etype'], 'part': '1'} for e in d['elements']]
    sections = []
    for sname, p in d['sections'].items():
        sections.append({'name': sname, 'E': _num(p['E']), 'rho': _num(p['rho']), 'A': _num(p['A']),
                         'I_y': _num(p['I_y']), 'I_z': _num(p['I_z']), 'J': _num(p['J']),
                         'poisson': _num(round(p['poisson'], 6)), 'm': _num(p['m']) if p.get('m') is not None else '',
                         'G': _num(p['G']) if p.get('G') is not None else '', 'kappa': 1, 'shear': False,
                         'massform': 'euler', 'e2': _vec(p['e2'], 3) if (p.get('e2') is not None and not is2) else ''})

    constraints = []
    for c in d['constraints']:
        if c['slaves'] is None:
            constraints.append({'name': c['name'], 'masters': _ranges(c['masters']), 'slaves': '', 'dofs': _dofs(c['dofs'])})
        else:       # pairs: keep the order
            constraints.append({'name': c['name'], 'masters': ','.join(str(n) for n in c['masters']),
                                'slaves': ','.join(str(n) for n in c['slaves']), 'dofs': _dofs(c['dofs'])})

    features, merged = [], {}
    cls = {'k': 'Spring', 'c': 'Dashpot', 'm': 'PointMass'}
    for f in d['features']:
        nodes_s = ','.join(str(n) for n in f['nodes'])
        if 'matrix' in f:
            features.append({'ftype': 'Matrix', 'mtype': f['type'], 'nodes': nodes_s,
                             'dofs': ','.join(str(x) for x in f['dofs']), 'value': 0,
                             'matrix': [[float(v) for v in row] for row in f['matrix']], 'name': f.get('name', '')})
            continue
        key = (f['type'], nodes_s, float(f['value']))
        if key in merged:           # same feature on more DOFs of the same node(s)
            ex = merged[key]
            ex['dofs'] = ','.join(str(x) for x in sorted(set(map(int, ex['dofs'].split(','))) | set(f['dofs'])))
            continue
        item = {'ftype': cls[f['type']], 'nodes': nodes_s, 'dofs': ','.join(str(x) for x in f['dofs']),
                'value': _num(f['value']), 'name': f.get('name', '')}
        merged[key] = item
        features.append(item)

    forces = []
    for i, f in enumerate(d['forces'], 1):
        nm = f['name'] + (f" ({f['step']})" if f.get('step') else '')
        forces.append({'name': nm, 'nodes': _ranges(f['nodes']), 'dof': int(f['dof']), 'amp': _num(f['amp']),
                       'mode': 'constant', 'texpr': '', 'case': 'analysis'})

    element_loads = []
    for e in d['element_loads']:
        nm = e['name'] + (f" ({e['step']})" if e.get('step') else '')
        item = {'name': nm, 'target': 'all' if e['elements'] is None else 'list',
                'elements': '' if e['elements'] is None else _ranges(e['elements']), 'section': '',
                'value': 0, 'g': 9.81, 'direction': _vec(e['direction'], 2 if is2 else 3),
                'include_moments': True, 'mode': 'constant', 'case': 'analysis'}
        if e['option'] == 'gravity':
            item.update(option='gravity', fun='sec.rho*sec.A*9.81', g=_num(e['g']))
        else:
            item.update(option='fun', fun=repr(_num(e['value'])))
        element_loads.append(item)

    analysis = {}
    a = d.get('analysis')
    if a:
        analysis['kind'] = a['kind']
        if a.get('n_modes'):
            analysis['nModes'] = a['n_modes']

    print(f"Imported {len(nodes)} nodes, {len(elements)} elements, {len(sections)} sections, "
          f"{len(constraints)} constraints, {len(features)} features, {len(forces)} nodal loads, "
          f"{len(element_loads)} element loads ({len(d['warnings'])} warnings).")
    model = {'format': FORMAT, 'version': 1, 'name': name,
             'description': 'Imported from Abaqus' + (f" ({len(d['warnings'])} import warnings, see notes)." if d['warnings'] else '.'),
             'notes': '\n'.join(d['warnings']), 'domain': d['domain'], 'nodes': nodes, 'elements': elements,
             'sections': sections, 'constraints': constraints, 'features': features, 'forces': forces,
             'element_loads': element_loads, 'warnings': d['warnings']}
    if analysis:
        model['analysis'] = analysis
    return model


# ------------------------------------------------------------------ NovaFrame
def from_novaframe(text, name='NovaFrame model'):
    """GUI model from the text of a NovaFrame .inp file, using ``fe.Part.from_novaframe``.

    Only the geometry (nodes and two-node elements) is imported; all elements get one placeholder section.
    """
    from beef import fe

    tmp = tempfile.NamedTemporaryFile('w', suffix='.inp', delete=False, encoding='utf8')
    try:
        tmp.write(text)
        tmp.close()
        try:
            part = fe.Part.from_novaframe(tmp.name)
        except Exception as exc:
            raise UserError(f'Could not import NovaFrame file: {type(exc).__name__}: {exc}')
    finally:
        os.unlink(tmp.name)

    if not part.elements:
        raise UserError('No ELEMINS records found in the NovaFrame file.')

    nodes = []
    for n in sorted(part.nodes, key=lambda n: n.label):
        x, y, z = (list(n.coordinates) + [0, 0, 0])[:3]
        nodes.append({'label': int(n.label), 'x': _num(x), 'y': _num(y), 'z': _num(z)})
    elements = [{'label': int(el.label), 'n1': int(el.nodes[0].label), 'n2': int(el.nodes[1].label),
                 'section': 'generic', 'etype': 'beam', 'part': '1'}
                for el in sorted(part.elements, key=lambda el: el.label)]
    warnings = ['NovaFrame import: geometry only. All elements use the placeholder section "generic"; '
                'set the section properties.']
    print('Warning:', warnings[0])
    print(f'Imported {len(nodes)} nodes, {len(elements)} elements.')
    return {'format': FORMAT, 'version': 1, 'name': name,
            'description': 'Imported from NovaFrame (geometry only; placeholder section properties).',
            'domain': '3d', 'nodes': nodes, 'elements': elements, 'sections': [dict(PLACEHOLDER_SECTION)],
            'constraints': [], 'features': [], 'forces': [], 'element_loads': [], 'warnings': warnings}
