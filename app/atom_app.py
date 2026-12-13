"""ATOM demo page: price one US economy flight and watch the random forest decide.

Run from the project root:  uv run streamlit run app/atom_app.py
Needs data/models/atom_random_forest.joblib (notebook 04) and demo_lookup.csv
(uv run python -m scripts.predict).
"""

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import predict  # noqa: E402

AIRPORTS = {
    'ATL': 'Atlanta', 'BOS': 'Boston', 'CLT': 'Charlotte', 'DEN': 'Denver',
    'DFW': 'Dallas/Fort Worth', 'DTW': 'Detroit', 'EWR': 'Newark', 'IAD': 'Washington Dulles',
    'JFK': 'New York JFK', 'LAX': 'Los Angeles', 'LGA': 'New York LaGuardia', 'MIA': 'Miami',
    'OAK': 'Oakland', 'ORD': 'Chicago O\'Hare', 'PHL': 'Philadelphia', 'SFO': 'San Francisco',
}
FIRST_FLIGHT, LAST_FLIGHT = date(2022, 4, 17), date(2022, 11, 19)  # flight dates in our data
LOGO = (ROOT / 'app' / 'logo.svg').read_text()
PANEL = (ROOT / 'app' / 'forest_run.html').read_text()

st.set_page_config(page_title='ATOM', page_icon=str(ROOT / 'app' / 'logo.svg'), layout='wide')
st.markdown("""<style>
#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"] {display: none;}
.block-container {padding-top: 0; max-width: 1240px;}
.atom-bar {position: relative; left: 50%; width: 100vw; margin-left: -50vw; background: #003342;
  height: 64px; display: flex; align-items: center; margin-bottom: 28px;}
.atom-bar div {width: 100%; max-width: 1240px; margin: 0 auto; padding: 0 1rem; display: flex;
  align-items: center; gap: 12px; color: #fff; font: 700 26px Arial, sans-serif; letter-spacing: -0.5px;}
.atom-bar svg {width: 34px; height: 34px;}
[data-testid="stVerticalBlockBorderWrapper"] {background: #fff;}
h3 {letter-spacing: -0.4px;}
</style>""", unsafe_allow_html=True)
st.markdown(f'<div class="atom-bar"><div>{LOGO}<span>ATOM</span></div></div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner='Loading the model…')
def load():
    return predict.load_model(), predict.load_lookup()


model, lookup = load()
left, right = st.columns([5, 7], gap='large')

with left, st.container(border=True):
    st.subheader('Price a flight')
    a, b = st.columns(2)
    name = lambda code: f'{AIRPORTS.get(code, code)} ({code})'
    origin = a.selectbox('From', predict.options(lookup), index=predict.options(lookup).index('JFK'),
                         format_func=name)
    destinations = predict.options(lookup, origin)
    destination = b.selectbox('To', destinations, format_func=name,
                              index=destinations.index('LAX') if 'LAX' in destinations else 0)
    airlines = predict.options(lookup, origin, destination)
    airline = st.selectbox('Airline', airlines, index=airlines.index('Delta') if 'Delta' in airlines else 0)
    stops = predict.nonstop_options(lookup, origin, destination, airline)
    c, d = st.columns(2)
    flight_date = c.date_input('Flight date', date(2022, 7, 15), FIRST_FLIGHT, LAST_FLIGHT,
                               format='DD/MM/YYYY')
    first_booking = max(flight_date - timedelta(days=60), date(2022, 4, 16))  # first search date
    booking_date = d.date_input('Booking date', max(flight_date - timedelta(days=44), first_booking),
                                first_booking, flight_date - timedelta(days=1),
                                format='DD/MM/YYYY', key=f'booking-{flight_date}')
    e, f = st.columns(2)
    if len(stops) == 2:
        nonstop = e.toggle('Non-stop', value=True)
    else:
        nonstop = bool(stops[0])
        e.caption('Non-stop only' if nonstop else 'Connecting only')
    basic = f.toggle('Basic economy', value=False)
    clicked = st.button('Predict price', type='primary', use_container_width=True)

if clicked:
    try:
        ticket = predict.make_ticket(lookup, origin, destination, airline, nonstop, basic,
                                     flight_date, booking_date)
        result = predict.explain(model, lookup, ticket)
        result['route'] = f'{origin} → {destination} on {airline} {"non-stop" if nonstop else "connecting"}'
        st.session_state['result'] = result
        st.session_state['run'] = st.session_state.get('run', 0) + 1
    except ValueError as error:
        st.session_state.pop('result', None)
        left.error(str(error))

result = st.session_state.get('result')
animate = clicked and result is not None
html = PANEL.replace('__DATA__', json.dumps(result)).replace('__ANIMATE__', json.dumps(animate))
with right:
    st.iframe(html, height=720)  # our own template + model output only
