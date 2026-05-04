import pytest
from app import app, db, User, Essay

@pytest.fixture(autouse=True)
def mock_model(monkeypatch):
    def fake_score_essay(text):
        return 3.5
    monkeypatch.setattr("app.score_essay", fake_score_essay)

@pytest.fixture
def client():
    app.config['TESTING'] = True
    app.config['WTF_CSRF_ENABLED'] = False
    app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///:memory:'

    with app.test_client() as client:
        with app.app_context():
            db.create_all()

            user = User(username="testuser", email="test@test.com")
            user.set_password("12345678")
            db.session.add(user)
            db.session.commit()

        yield client

        with app.app_context():
            db.drop_all()

def login(client):
    return client.post('/login', data={
        'username': 'testuser',
        'password': '12345678'
    }, follow_redirects=True)

def test_index_redirect(client):
    response = client.get('/')
    assert response.status_code == 302

def test_login(client):
    response = login(client)
    assert response.status_code == 200

def test_login_fail(client):
    response = client.post('/login', data={
        'username': 'wrong',
        'password': 'wrong'
    }, follow_redirects=True)

    assert b'Invalid username or password' in response.data

def test_empty_essay(client):
    login(client)

    with app.app_context():
        before_count = Essay.query.count()

    response = client.post('/', data={
        'essay': ''
    }, follow_redirects=True)

    assert response.status_code == 200

    with app.app_context():
        after_count = Essay.query.count()

    assert after_count == before_count

def test_essay_submission(client):
    login(client)

    response = client.post('/', data={
        'essay': 'This is a test essay.'
    }, follow_redirects=True)

    assert response.status_code == 200
    assert b'score' in response.data.lower()

def test_history(client):
    login(client)

    client.post('/', data={
        'essay': 'Test history essay'
    })

    response = client.get('/history')
    assert response.status_code == 200

def test_download_pdf(client):
    login(client)

    client.post('/', data={
        'essay': 'Test pdf'
    })

    with app.app_context():
        essay = Essay.query.first()

    response = client.get(f'/download_pdf/{essay.id}')

    assert response.status_code == 200
    assert response.content_type == 'application/pdf'

def test_download_pdf_invalid(client):
    login(client)

    response = client.get('/download_pdf/999')
    assert response.status_code == 404

def test_profile(client):
    login(client)

    response = client.get('/profile')
    assert response.status_code == 200

def test_logout(client):
    login(client)

    response = client.get('/logout', follow_redirects=True)
    assert response.status_code == 200

def test_register_fail(client):
    response = client.post('/register', data={
        'username': 'newuser',
        'email': 'new@test.com',
        'verification_code': '000000',
        'password': '12345678',
        'password2': '12345678'
    }, follow_redirects=True)

    assert response.status_code == 200

def test_send_code(client):
    response = client.post('/send-code', json={
        'email': 'test@test.com'
    })

    assert response.status_code in [200, 500]

def test_compare_invalid(client):
    login(client)

    response = client.post('/compare', data={
        'essay_ids': []
    }, follow_redirects=True)

    assert response.status_code == 200

def test_result_invalid(client):
    login(client)

    response = client.get('/result/999')

    assert response.status_code in [404, 302]

def test_forgot_password_page(client):
    response = client.get('/forgot_password')
    assert response.status_code == 200

def test_set_new_password_redirect(client):
    response = client.get('/set_new_password', follow_redirects=True)
    assert response.status_code == 200

import io

def test_upload_invalid_file(client):
    login(client)

    data = {
        'document': (io.BytesIO(b"fake content"), 'test.txt')
    }

    response = client.post('/', data=data, content_type='multipart/form-data')

    assert response.status_code == 200

import docx

def test_upload_docx(client):
    login(client)

    doc = docx.Document()
    doc.add_paragraph("This is a test essay.")

    file_stream = io.BytesIO()
    doc.save(file_stream)
    file_stream.seek(0)

    data = {
        'document': (file_stream, 'test.docx')
    }

    response = client.post('/', data=data, content_type='multipart/form-data')

    assert response.status_code == 200

from reportlab.pdfgen import canvas

def test_upload_pdf(client):
    login(client)

    file_stream = io.BytesIO()
    c = canvas.Canvas(file_stream)
    c.drawString(100, 750, "This is a PDF essay.")
    c.save()
    file_stream.seek(0)

    data = {
        'document': (file_stream, 'test.pdf')
    }

    response = client.post('/', data=data, content_type='multipart/form-data')

    assert response.status_code == 200

def test_compare_success(client):
    login(client)

    client.post('/', data={'essay': 'Essay 1'})
    client.post('/', data={'essay': 'Essay 2'})

    with app.app_context():
        essays = Essay.query.all()

    response = client.post('/compare', data={
        'essay_ids': [str(essays[0].id), str(essays[1].id)]
    })

    assert response.status_code == 200

def test_result_success(client):
    login(client)

    client.post('/', data={'essay': 'Test essay'})

    with app.app_context():
        essay = Essay.query.first()

    response = client.get(f'/result/{essay.id}')

    assert response.status_code == 200

from scorer import score_essay

def test_score_basic():
    score = score_essay("This is a simple essay for testing.")
    assert isinstance(score, float) or isinstance(score, int)


def test_score_empty():
    score = score_essay("")
    assert isinstance(score, float) or isinstance(score, int)