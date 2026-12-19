"""Charging points (OpenChargeMap) and heating degree days (ERA5) per LAU. Output: data/city_panel_augmented.csv"""
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]

def main():
    df = pd.read_csv(ROOT / 'data/city_panel_emissions.csv')
    lau = gpd.read_file(ROOT / 'data/boundary/eu14_city.gpkg').to_crs(4326)
    lau = lau.rename(columns={'GISCO_ID': 'city'})
    pts = lau.to_crs(3035).centroid.to_crs(4326)
    with xr.open_dataset(ROOT / 'data/climate/era5_t2m_eu14_2011_2023.nc') as ds:
        t = ds.t2m.sel(latitude=xr.DataArray(pts.y.to_numpy(), dims='city'),
                       longitude=xr.DataArray(pts.x.to_numpy(), dims='city'),
                       method='nearest').values - 273.15
        dates = pd.DatetimeIndex(ds.valid_time.values)
    days = np.array([31,28,31,30,31,30,31,31,30,31,30,31])[dates.month-1]
    records = []
    for year in sorted(df.year.unique()):
        idx = dates.year == year
        records.append(pd.DataFrame({'city': lau.city.to_numpy(), 'year': year,
            'HDD': (np.maximum(15-t[idx],0)*days[idx,None]).sum(axis=0),
            'CDD': (np.maximum(t[idx]-22,0)*days[idx,None]).sum(axis=0)}))
    weather = pd.concat(records, ignore_index=True)
    ocm = pd.read_csv(ROOT / 'data/chargers/ocm_eu14.csv')
    ocm = ocm.dropna(subset=['lat','lon','year_created']).copy()
    ocm['year_created'] = ocm.year_created.astype(int)
    ocm['n_points'] = ocm.n_points.fillna(1).astype(int)
    points = gpd.GeoDataFrame(ocm, geometry=gpd.points_from_xy(ocm.lon,ocm.lat), crs=4326)
    joined = gpd.sjoin(points, lau[['city','geometry']], how='inner', predicate='within')
    annual = joined.groupby(['city','year_created']).n_points.sum()
    chargers = df[['city','year']].copy()
    chargers['added'] = annual.reindex(pd.MultiIndex.from_frame(chargers), fill_value=0).to_numpy()
    chargers = chargers.sort_values(['city','year'])
    chargers['n_points_cum'] = chargers.groupby('city').added.cumsum()
    df = df.merge(weather,on=['city','year'],validate='one_to_one').merge(
        chargers[['city','year','n_points_cum']],on=['city','year'],validate='one_to_one')
    df.to_csv(ROOT / 'data/city_panel_augmented.csv',index=False)
    maps = df.groupby('city').agg(saved_mean=('saved_per_EV','mean'),HDD_mean=('HDD','mean')).reset_index()
    maps = maps.merge(df[df.year==2023][['city','n_points_cum']].rename(
        columns={'n_points_cum':'n_points_2023'}),on='city')
    maps = maps.merge(pd.DataFrame({'city':lau.city,'lon':pts.x,'lat':pts.y}),on='city')
    maps.to_csv(ROOT / 'data/city_map_data.csv',index=False)
    lau[['NAME_0','geometry']].dissolve(by='NAME_0').to_file(
        ROOT / 'data/boundary/eu14_country_borders.gpkg',driver='GPKG')
    print(f'LAU rows: {len(df):,}; chargers matched: {len(joined):,}/{len(points):,}',flush=True)

if __name__ == '__main__':
    main()
