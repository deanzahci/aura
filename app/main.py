from fastapi import FastAPI

app = FastAPI(title='AURA Demo API')

# include routes when implemented
#from app.routes import p300, mi_v3

# app.include_router(p300.router, prefix='/p300')
# app.include_router(mi_v3.router, prefix='/mi_v3')

@app.get('/')
def root():
    return {'status': 'AURA API skeleton ready'}
