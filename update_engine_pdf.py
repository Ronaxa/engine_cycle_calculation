"""Recompute the pi_k=5 notebook read-only and build its parameter ledger."""
import ast
import contextlib
import copy
import hashlib
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace
import warnings

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/'pi_k = 5'/'turbine_manual_calculator.ipynb'
OUT = ROOT/'output'/'pdf'
OUT.mkdir(parents=True, exist_ok=True)

LABELS = dict(
    pi_k='Степень повышения давления компрессора', T2='Статическая температура за РК',
    T3='Полная температура после компрессора', T4='Полная температура после ТК',
    T5_total='Полная температура после СТ', T5='Статическая температура после СТ',
    Tg='Полная температура перед ТК', pg='Полное давление перед ТК',
    p3='Полное давление после компрессора', p4='Полное давление после ТК',
    p5_total='Полное давление после СТ', p5='Статическое давление после СТ',
    pi_v='Степень повышения давления во входе', M_flight='Число Маха полёта',
    cp_in='Теплоёмкость воздуха на входе', k_in='Показатель адиабаты на входе',
    cp_k='Средняя теплоёмкость компрессора', k_k='Средний показатель адиабаты компрессора',
    eta_k='Адиабатический КПД компрессора', cp_gg='Средняя теплоёмкость ТК',
    k_gg='Средний показатель адиабаты ТК', M5='Число Маха после СТ',
    cp5='Теплоёмкость на выходе СТ', k5='Показатель адиабаты на выходе СТ',
    cp_pt='Средняя теплоёмкость СТ', k_pt='Средний показатель адиабаты СТ',
    L_k='Удельная работа компрессора', L_gg='Удельная работа ТК',
    L_pt='Удельная работа СТ', pi_gg='Полная степень расширения ТК',
    pi_pt='Полная степень расширения СТ', eta_gg='Адиабатический КПД ТК', eta_pt='Адиабатический КПД СТ',
    gm='Топливо / воздух КС', alpha='Коэффициент избытка воздуха', b='Доля воздуха, поступившая в КС',
    fuel_air='Топливо / входной воздух', gas_air='Газ / входной воздух',
    G_air='Расход входного воздуха', G_comb_air='Расход воздуха КС', G_fuel='Расход топлива',
    G_gas='Расход газа', fuel_hour='Часовой расход топлива',
    N_compressor='Мощность компрессора', N_gg='Мощность ТК', N_pt='Мощность СТ',
    N_shaft='Полезная мощность после редуктора', N_equiv='Эквивалентная мощность, кВт',
    N_equiv_hp='Эквивалентная мощность, л.с.', N_specific='Удельная полезная мощность',
    N_equiv_specific='Удельная эквивалентная мощность', Ce_shaft='Удельный расход по мощности вала',
    Ce_equiv='Удельный расход по эквивалентной мощности', Ce_hp='Удельный расход по мощности в л.с.',
    eta_shaft='КПД по мощности вала', eta_equiv='КПД по эквивалентной мощности',
    Tc='Статическая температура среза сопла', pc='Статическое давление среза сопла',
    pi_nozzle='Степень расширения сопла', H_nozzle='Располагаемый перепад сопла',
    c_nozzle='Скорость истечения сопла', cp_nozzle='Средняя теплоёмкость сопла',
    k_nozzle='Средний показатель адиабаты сопла', R_specific='Удельная тяга сопла', R_nozzle='Тяга сопла',
    T0='Полная температура входа', T1='Статическая температура входа РК',
    T2_tot='Полная температура за ступенью с потерями', p0='Полное давление входа',
    p1='Статическое давление входа РК', p2='Статическое давление за РК',
    p2_tot='Полное давление за ступенью', cp='Средняя теплоёмкость', k='Показатель адиабаты',
    G='Расход газа', v1='Удельный объём перед РК', v2='Удельный объём после РК',
    H0='Располагаемый перепад ступени', Hc='Перепад в СА', Hl='Перепад в РК',
    Lu='Окружная работа', LT='Полезная работа ступени', N='Мощность ступени',
    pi_tot='Полная степень расширения', pi_static='p* входа / p выхода',
    n='Частота вращения', c0_ad='Адиабатическая скорость', c1='Абсолютная скорость перед РК',
    c1u='Окружная составляющая перед РК', c1a='Осевая составляющая перед РК',
    u1='Окружная скорость входа РК', w1='Относительная скорость входа РК',
    c2='Абсолютная скорость выхода РК', c2u='Окружная составляющая против вращения',
    c2a='Осевая составляющая выхода РК', u2='Окружная скорость выхода РК', w2='Относительная скорость выхода РК',
    alpha1='Угол α1 перед РК', alpha2='Угол α2 после РК', beta1='Угол β1', beta2='Угол β2',
    turn='Поворот потока в РК', uc0='Отношение u2/c0', rho='Реактивность среднего сечения',
    rho_poly='Реактивность по полиному', rho_root='Реактивность у корня', rho_tip='Реактивность на периферии',
    eta_u='Окружной КПД', eta_T='Мощностной КПД', eta_l='Лопаточный КПД',
    eta_l_tv='Лопаточный КПД с трением диска', eta_tot='Полный адиабатический КПД',
    h_c='Профильные потери СА', h_l='Профильные потери РК', h_v='Потери выходной скорости',
    h_z='Потери радиального зазора', h_tv='Потери трения и вентиляции', N_tv='Мощность трения и вентиляции',
    xi_c='Относительные потери СА', xi_l='Относительные потери РК', xi_v='Относительные потери выхода',
    xi_z='Относительные потери зазора', xi_tv='Относительные потери трения',
    M_c1='Число Маха c1', M_w1='Число Маха w1', M_c2='Число Маха c2', M_w2='Число Маха w2',
    A_T='Кольцевая площадь за РК', sigma='Напряжение по Kn', sigma_78='Проверочная оценка напряжения',
    n_crit='Предельная частота по оценке Kn', n_margin='Отношение nкр/n',
    D_hub='Диаметр втулки', l_sa_in='Высота входа СА', l_sa_exit='Высота выхода СА',
    l1='Высота входа РК', l2='Высота выхода РК', D_sa_exit='Средний диаметр выхода СА',
    D1='Средний диаметр входа РК', D2='Средний диаметр выхода РК', b_c='Осевая ширина СА',
    b_l='Осевая ширина РК', s_c='Свободный зазор СА-РК', s_l='Дополнительный зазор за РК',
    lD1='l1/D1', lD2='l2/D2', gamma_sa='Наклон наружной стенки СА', gamma='Наклон наружной стенки РК',
    M_sa_in='Число Маха входа СА', M_sa_exit='Число Маха выхода СА',
    ca_sa_in='Осевая скорость входа СА', ca_sa_exit='Осевая скорость выхода СА',
    c_sa_in='Абсолютная скорость входа СА', c_sa_exit='Абсолютная скорость выхода СА',
)


def root_scalar(f, bracket=None, x0=None, x1=None, method=None, maxiter=150, xtol=1e-10):
    if bracket is not None:
        lo, hi = bracket
        flo, fhi = f(lo), f(hi)
        if flo*fhi > 0:
            raise ValueError('Root is not bracketed')
        for _ in range(maxiter):
            mid = (lo+hi)/2
            fm = f(mid)
            if fm == 0 or hi-lo <= xtol:
                return SimpleNamespace(root=mid, converged=True)
            if fm*flo > 0:
                lo, flo = mid, fm
            else:
                hi = mid
        return SimpleNamespace(root=mid, converged=False)
    f0, f1 = f(x0), f(x1)
    for _ in range(maxiter):
        if f0 == f1:
            return SimpleNamespace(root=x1, converged=abs(f1)<1e-8)
        x2 = x1-f1*(x1-x0)/(f1-f0)
        f2 = f(x2)
        if abs(x2-x1) < xtol:
            return SimpleNamespace(root=x2, converged=True)
        x0, x1, f0, f1 = x1, x2, f1, f2
    return SimpleNamespace(root=x1, converged=False)


def calculate():
    ns = dict(np=np, pd=pd, math=math, copy=copy, warnings=warnings,
              root_scalar=root_scalar, display=lambda *args: None)
    notebook = json.loads(SOURCE.read_text(encoding='utf-8'))
    transcript = io.StringIO()
    with contextlib.redirect_stdout(transcript):
        for index, cell in enumerate(notebook['cells']):
            if cell['cell_type'] != 'code' or index == 64:
                continue
            source = ''.join(cell['source'])
            if index == 56:
                source = source.split('fig, axs =')[0]
            if index == 62:
                source = source.split("if bool(rt['converged'])")[0]
            tree = ast.parse(source)
            tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
            exec(compile(tree, f'{SOURCE.name}:cell{index}', 'exec'), ns)
    assert ns['PI_K_SELECTED'] == 5 and ns['PI_K'] == 5
    assert all(ns['hard_checks'].values())
    assert ns['continuity_df']['Относительная невязка'].max() < 1e-8
    (OUT/'calculation_log_pi_k_5.txt').write_text(transcript.getvalue(), encoding='utf-8')
    return ns


def fmt(value):
    if isinstance(value, (bool, np.bool_)):
        return 'Да' if value else 'Нет'
    if isinstance(value, str):
        return value
    if value is None or pd.isna(value):
        return '-'
    value = float(value)
    if abs(value) > 0 and abs(value) < 1e-4:
        return f'{value:.4g}'.replace('.', ',')
    return f'{value:,.5f}'.rstrip('0').rstrip('.').replace(',', ' ').replace('.', ',')


def build(ns):
    fonts = Path('C:/Windows/Fonts')
    pdfmetrics.registerFont(TTFont('Report', str(fonts/'arial.ttf')))
    pdfmetrics.registerFont(TTFont('ReportBold', str(fonts/'arialbd.ttf')))
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle('TitleRu', fontName='ReportBold', fontSize=20, leading=25, textColor=colors.HexColor('#143047'), spaceAfter=16))
    styles.add(ParagraphStyle('HeadingRu', fontName='ReportBold', fontSize=14, leading=18, spaceAfter=12, textColor=colors.HexColor('#143047')))
    styles.add(ParagraphStyle('BodyRu', fontName='Report', fontSize=9, leading=13, spaceAfter=9))
    styles.add(ParagraphStyle('CellRu', fontName='Report', fontSize=8, leading=10))
    styles.add(ParagraphStyle('HeadRu', fontName='ReportBold', fontSize=8, leading=10, textColor=colors.white))
    story = []
    def p(text, style='BodyRu'):
        from xml.sax.saxutils import escape
        return Paragraph(escape(str(text)), styles[style])
    def table(headers, rows, widths=None):
        if widths is None:
            widths = [245]+[(511-245)/(len(headers)-1)]*(len(headers)-1)
        data = [[p(x, 'HeadRu') for x in headers]]+[[p(x if isinstance(x,str) else fmt(x), 'CellRu') for x in row] for row in rows]
        t = Table(data, colWidths=widths, repeatRows=1, hAlign='LEFT')
        t.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#24465b')),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f1f5f7')]),
            ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),
            ('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),5),
            ('BOTTOMPADDING',(0,0),(-1,-1),5),
            ('LINEBELOW',(0,0),(-1,0),0.5,colors.HexColor('#24465b')),
        ]))
        story.append(t); story.append(Spacer(1,10))
    def page(title):
        if story:
            story.append(PageBreak())
        story.append(p(title,'HeadingRu'))
    def frame(df):
        table([df.index.name or 'Параметр']+list(df.columns), [[str(i)]+list(row) for i,row in df.iterrows()])
    def stage_page(title, spec):
        page(title)
        table(['Параметр / ключ модели','Ед.','ТК','СТ'],
              [[f'{label} ({key})',unit,ns['rt'][key]*factor,ns['rs'][key]*factor] for key,label,unit,factor in spec], [255,56,100,100])

    tk, st, s = ns['rt'], ns['rs'], ns['s']
    story.append(p('Параметры двигателя','TitleRu'))
    story.append(p('πк = 5 | ТВД 150 л.с. | свободная силовая турбина'))
    story.append(p('Актуализировано 24.11.2026 по повторному выполнению кода pi_k = 5/turbine_manual_calculator.ipynb. Старые сохранённые выводы ячеек не использовались.'))
    table(['Основной параметр','ТК','СТ'],[
        ['Частота вращения, об/мин',tk['n'],st['n']],
        ['Диаметр втулки, мм',tk['D_hub']*1000,st['D_hub']*1000],
        ['Высота входа РК, мм',tk['l1']*1000,st['l1']*1000],
        ['Высота выхода РК, мм',tk['l2']*1000,st['l2']*1000],
        ['Напряжение Kn, МПа',tk['sigma'],st['sigma']],
        ['Лопаточный КПД',tk['eta_l'],st['eta_l']],
        ['Реактивность у корня',tk['rho_root'],st['rho_root']],
    ])
    story.append(p('ТК - турбина компрессора; СТ - силовая турбина; СА - сопловой аппарат; РК - рабочее колесо. СА, свободный зазор и РК имеют общий прямолинейный наружный контур 12°.'))
    story.append(p('65 000 об/мин задано только для СТ. Проверки прочности используют приближённый критерий 300 МПа. Предел nкр по этой оценке не является собственной критической частотой ротора.'))
    story.append(p('Корневой ноутбук находится в состоянии Git-конфликта. Для этой ведомости использована исправная версия πк=5, указанная также источником в предыдущем PDF. Оба исходных ноутбука оставлены без изменений.'))

    page('1. Исходные данные двигателя')
    inputs = [('power_hp','Мощность','л.с.'),('power_kw','Полезная мощность','кВт'),('HP_TO_KW','Перевод л.с. в кВт','кВт/л.с.'),('T_a','Температура атмосферы','К'),('p_a','Давление атмосферы','кПа'),('velocity','Скорость полёта','м/с'),('T_g','Температура перед ТК','К'),('eta_k_poly','Политропный КПД компрессора','-'),('sigma_in','Сохранение давления входа','-'),('sigma_burn','Сохранение давления КС','-'),('eta_burn','Полнота сгорания','-'),('eta_m_gg','Механический КПД ТК','-'),('eta_m_pt','Механический КПД СТ','-'),('eta_red','КПД редуктора','-'),('g_leak','Невозвратная утечка воздуха','-'),('g_cool','Охлаждающий отбор','-'),('Q_lhv','Теплота сгорания','кДж/кг'),('l0','Стехиометрический воздух','кг/кг'),('T_ref','Опорная температура','К'),('R_air','Газовая постоянная воздуха','кДж/(кг·К)'),('R_gas','Газовая постоянная газа','кДж/(кг·К)')]
    table(['Параметр / ключ','Ед.','Значение'],[[f'{label} ({key})',unit,ns[key]] for key,label,unit in inputs],[345,65,101])

    cycle_specs = [
      ('2. Цикл: состояния и свойства', 'pi_k T2 p2 pi_v M_flight cp_in k_in T3 p3 cp_k k_k eta_k Tg pg T4 p4 cp_gg k_gg T5_total p5_total T5 p5 M5 cp5 k5 cp_pt k_pt'),
      ('3. Цикл: работы, расходы и экономичность', 'L_k L_gg pi_gg eta_gg L_pt pi_pt eta_pt gm alpha b fuel_air gas_air G_air G_comb_air G_fuel G_gas fuel_hour N_compressor N_gg N_pt N_shaft N_equiv N_equiv_hp N_specific N_equiv_specific Ce_shaft Ce_equiv Ce_hp eta_shaft eta_equiv'),
      ('4. Выпуск и согласование', 'Tc pc pi_nozzle H_nozzle c_nozzle cp_nozzle k_nozzle R_specific R_nozzle')]
    for title, keys in cycle_specs:
        page(title)
        story.append(p('Обозначения сохранены как в ноутбуке. В цикле: T - К; p - кПа; cp - кДж/(кг·К); L и H - кДж/кг; G - кг/с; N - кВт; скорости - м/с. fuel_hour - кг/ч; Ce_shaft/ Ce_equiv - кг/(кВт·ч); Ce_hp - кг/(л.с.·ч); R_nozzle - Н.'))
        cycle_labels = dict(LABELS,T2='Полная температура входа компрессора',p2='Полное давление входа компрессора')
        table(['Параметр цикла / ключ','Значение'], [[f'{cycle_labels.get(key,key)} ({key})',s[key]] for key in keys.split() if key in s], [370,141])
        if title.startswith('4.'):
            table(['Настройка после согласования','Значение'],[[key,ns[key]] for key in ['pi_nozzle_static','c_pt_exit','phi_nozzle','beta_prop','eta_prop','eta_gg_poly','eta_pt_poly']])
            table(['Согласуемая величина','Ступени','Цикл'],[
                ['G газа, кг/с',tk['G'],s['G_gas']],['T* после ТК, К',tk['T2_tot'],s['T4']],['p* после ТК, кПа',tk['p2_tot']/1000,s['p4']],['T* после СТ, К',st['T2_tot'],s['T5_total']],['p* после СТ, кПа',st['p2_tot']/1000,s['p5_total']]])

    def spec(keys, unit='-', factor=1):
        return [(k,LABELS.get(k,k),unit,factor) for k in keys.split()]
    stage_page('5. Ступени: термодинамика и энергетика',
        spec('T0 T1 T2 T2_tot','К')+spec('p0 p1 p2 p2_tot','кПа',.001)+spec('cp','кДж/(кг·К)',.001)+spec('k')+spec('G','кг/с')+spec('v1 v2','м³/кг')+spec('H0 Hc Hl Lu LT','кДж/кг',.001)+spec('N','кВт',.001)+spec('pi_tot pi_static'))
    stage_page('6. Ступени: скорости, углы и КПД',spec('n','об/мин')+spec('c0_ad c1 c1u c1a u1 w1 c2 c2u c2a u2 w2','м/с')+spec('alpha1 alpha2 beta1 beta2 turn','°')+spec('uc0 rho rho_poly rho_root rho_tip eta_u eta_T eta_l eta_l_tv eta_tot'))
    stage_page('7. Потери, числа Маха и прочность',spec('h_c h_l h_v h_z h_tv','кДж/кг',.001)+spec('N_tv','кВт',.001)+spec('xi_c xi_l xi_v xi_z xi_tv M_c1 M_w1 M_c2 M_w2')+spec('A_T','см²',1e4)+spec('sigma sigma_78','МПа')+spec('n_crit','об/мин')+spec('n_margin'))
    stage_page('8. Геометрия СА, РК и перехода',spec('D_hub l_sa_in l_sa_exit l1 l2 D_sa_exit D1 D2 b_c b_l s_c s_l','мм',1000)+spec('lD1 lD2')+spec('gamma_sa gamma','°')+spec('M_sa_in M_sa_exit')+spec('ca_sa_in ca_sa_exit c_sa_in c_sa_exit','м/с'))
    story.append(p(f"Длина межтурбинного перехода: {fmt(ns['transition_length'](tk,st)*1000)} мм. Угол: {fmt(ns['transition_values'](tk,st)[1])}°. Углы потока α1 относятся ко входу РК; для выхода физического СА используется alpha_sa_exit."))

    page('9. Геометрия решёток')
    frame(ns['drawing_df'].T)
    story.append(p('Углы установки 65°/55° являются принятыми эскизными значениями этого ноутбука. Числа лопаток и ширины входят в замыкание предварительной модели потерь; полноценное профилирование каналов этим не заменяется.'))
    page('10. Оценка потерь решёток')
    frame(ns['rpz_loss_df'].T)
    story.append(p('Коэффициенты φ/ψ берутся из RPZ_SPEED_COEFS отдельно для четырёх венцов; общие COEF.phi/psi являются базой поправок чувствительности. Трение оценено приближённо через модель гладкой пластины, вязкость воздуха используется как приближение для газа. Горловина - кинематическая оценка.'))
    for name in ('ТК','СТ'):
        page(f'11. Треугольники в трёх сечениях: {name}')
        frame(ns['radial_triangle_table'].xs(name).T)
        story.append(p('c и w - м/с; r - мм; alpha/beta - градусы. c2u отсчитывается против вращения. Постоянная циркуляция в каждом сечении по высоте; осевые скорости постоянны. Локальные термодинамические состояния не замыкаются заново.'))

    page('12. Ограничения и согласование')
    table(['Жёсткий критерий','Результат'],[[key,'Выполнено' if value else 'Отклонение'] for key,value in ns['hard_checks'].items()],[410,101])
    table(['Желательный критерий','Результат'],[[key,'Выполнено' if value else 'Отклонение'] for key,value in ns['desired_checks'].items()],[410,101])
    page('13. Неразрывность и связь с циклом')
    frame(ns['continuity_df'].reset_index().set_index(['Турбина','Венец']).T)
    frame(ns['traceability_df'][['Относительная разница','Статус']])
    page('14. Коэффициенты и исходный вариант')
    table(['Коэффициент COEF','Значение'],list(ns['COEF'].items()))
    table(['Настройка','Значение'],[['RPZ_COUNTS',str(ns['RPZ_COUNTS'])],['RPZ_SPEED_COEFS',str(tuple(round(v,8) for v in ns['RPZ_SPEED_COEFS']))],['RPZ_EDGE_MM',ns['RPZ_EDGE_MM']],['SA_TK_INLET_HEIGHT_MM',ns['SA_TK_INLET_HEIGHT_MM']],['TK_UC0',ns['TK_UC0']],['TK_ALPHA1_DEG',ns['TK_ALPHA1_DEG']],['TK_ALPHA2_DEG',ns['TK_ALPHA2_DEG']],['ST_ALPHA1_DEG',ns['ST_ALPHA1_DEG']],['ST_ALPHA2_DEG',ns['ST_ALPHA2_DEG']],['TARGET_RPM',ns['TARGET_RPM']]])
    page('15. Чувствительность и теплофизический аудит')
    frame(ns['sensitivity_df'][['ηл ТК','ηл СТ','σ ТК, МПа','σ СТ, МПа','Все строгие условия']].T)
    if 'Ошибка' in ns['sensitivity_df'].columns:
        errors = ns['sensitivity_df']['Ошибка'].dropna()
        if len(errors):
            table(['Сценарий без согласованного решения','Ошибка'],list(errors.items()),[370,141])
    frame(ns['thermo_audit_df'])
    story.append(p('Чувствительность пересчитывает тот же вариант. Прочность материала и ресурс не подтверждены критерием Kn. В данной версии πк=5 нет расчёта параметра Ларсона–Миллера; данные из конфликтующей корневой версии не переносились.'))
    story.append(p('SHA-256 исходного ноутбука: '+hashlib.sha256(SOURCE.read_bytes()).hexdigest()))

    def footer(canvas, doc):
        canvas.setFont('Report',8)
        canvas.setFillColor(colors.HexColor('#536674'))
        canvas.drawString(42,815,'ТВД 150 л.с. | πк = 5 | актуализация 24.11.2026')
        canvas.drawRightString(553,26,str(doc.page))
    target = OUT/'turbine_parameters_pi_k_5.pdf'
    SimpleDocTemplate(str(target),pagesize=A4,rightMargin=42,leftMargin=42,topMargin=49,bottomMargin=42,
                      title='Параметры двигателя при πк=5',author='Расчёт по turbine_manual_calculator.ipynb').build(story,onFirstPage=footer,onLaterPages=footer)
    return target


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    state = calculate()
    target = build(state)
    print('PDF:',target)
    print('Summary:', {key:state[key] for key in ['D_HUB_MM','PI_K','RPZ_COUNTS']})
    for name in ['rt','rs']:
        print(name,{key:state[name][key] for key in ['n','G','sigma','eta_l','rho_root','l1','l2']})
