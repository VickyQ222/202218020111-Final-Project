import os
import re
import random
import json
from collections import Counter
from datetime import datetime

import language_tool_python
import nltk
from flask import Flask, render_template, request, redirect, url_for, flash, Response, jsonify, session
from flask_mail import Mail, Message
from flask_login import LoginManager, UserMixin, current_user, login_user, logout_user, login_required
from flask_sqlalchemy import SQLAlchemy
from flask_wtf import FlaskForm
from spellchecker import SpellChecker
from werkzeug.security import generate_password_hash, check_password_hash
from wtforms import StringField, PasswordField, SubmitField
from wtforms.validators import DataRequired, EqualTo, ValidationError, Length, Email
from weasyprint import HTML
import docx
from PyPDF2 import PdfReader
import io

from scorer import load_model, score_essay

app = Flask(__name__)

app.config['SECRET_KEY'] = os.getenv('SECRET_KEY') or os.urandom(16).hex()
app.config['MAIL_SERVER'] = 'smtp.qq.com'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USE_SSL'] = False
app.config['MAIL_USERNAME'] = os.getenv('MAIL_USERNAME')
app.config['MAIL_PASSWORD'] = os.getenv('MAIL_PASSWORD')
app.config['MAIL_DEFAULT_SENDER'] = os.getenv('MAIL_USERNAME')
mail = Mail(app)

if not app.config.get('MAIL_USERNAME') or not app.config.get('MAIL_PASSWORD'):
    raise ValueError("邮件配置缺失：请在终端使用 export 命令设置 MAIL_USERNAME 和 MAIL_PASSWORD")

basedir = os.path.abspath(os.path.dirname(__file__))
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(basedir, 'data.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(64), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(128))
    is_confirmed = db.Column(db.Boolean, default=False)
    confirmed_on = db.Column(db.DateTime, nullable=True)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)


class Essay(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    content = db.Column(db.Text, nullable=False)
    score = db.Column(db.Integer, nullable=False)
    feedback = db.Column(db.JSON, nullable=True)
    timestamp = db.Column(db.DateTime, default=db.func.now())
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


# --- Form Definition --- #
class RegistrationForm(FlaskForm):
    username = StringField('Username', validators=[DataRequired()])
    email = StringField('Email', validators=[DataRequired(), Email()])
    verification_code = StringField('Verification Code', validators=[DataRequired(), Length(min=6, max=6)])
    password = PasswordField('Password',
                             validators=[DataRequired(), Length(min=8, max=8, message='密码长度必须为8位')])
    password2 = PasswordField(
        'Repeat Password', validators=[DataRequired(), EqualTo('password', message='Passwords must match.')])
    submit = SubmitField('Register')

    def validate_username(self, username):
        user = User.query.filter_by(username=username.data).first()
        if user is not None:
            raise ValidationError('This username is already taken.')

    def validate_email(self, email):
        user = User.query.filter_by(email=email.data.lower()).first()
        if user:
            raise ValidationError('That email is already registered.')


class LoginForm(FlaskForm):
    username = StringField('Username', validators=[DataRequired()])
    password = PasswordField('Password', validators=[DataRequired()])
    submit = SubmitField('Login')


class ForgotPasswordForm(FlaskForm):
    email = StringField('Email', validators=[DataRequired(), Email()])
    verification_code = StringField('Verification Code', validators=[DataRequired(), Length(min=6, max=6)])
    submit = SubmitField('Verify & Proceed')


class ResetPasswordForm(FlaskForm):
    password = PasswordField('New Password', validators=[DataRequired(), Length(min=8, max=8, message='密码长度必须为8位')])
    password2 = PasswordField(
        'Repeat New Password', validators=[DataRequired(), EqualTo('password', message='Passwords must match.')])
    submit = SubmitField('Reset Password')


# --- Authentication Routes --- #
@app.route('/send-code', methods=['POST'])
def send_code():
    data = request.get_json(force=True)
    email = data.get('email', '').strip()
    if not email:
        return jsonify({'error': 'Email is required.'}), 400
    code = str(random.randint(100000, 999999))
    session['verification_code'] = code
    session['verification_email'] = email.lower()
    try:
        html = render_template('email/verify_code.html', code=code)
        send_email(email, "Your Verification Code", html)
        return jsonify({'success': 'Verification code sent.'}), 200
    except Exception as e:
        print('EMAIL ERROR:', e)
        return jsonify({'error': f'Could not send email: {str(e)}'}), 500


@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    form = RegistrationForm()
    if form.validate_on_submit():
        if ('verification_code' not in session or
            session.get('verification_email', '').lower() != form.email.data.lower() or
            session.get('verification_code') != form.verification_code.data):
            flash('Invalid or expired verification code.', 'danger')
            return render_template('register.html', title='Register', form=form)

        user = User(username=form.username.data,
                    email=form.email.data.lower(),
                    is_confirmed=True,
                    confirmed_on=datetime.utcnow())
        user.set_password(form.password.data)
        db.session.add(user)
        db.session.commit()

        session.pop('verification_code', None)
        session.pop('verification_email', None)

        flash('Registration successful! Please log in.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html', title='Register', form=form)


@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    form = LoginForm()
    if form.validate_on_submit():
        user = User.query.filter_by(username=form.username.data).first()
        if user is None or not user.check_password(form.password.data):
            flash('Invalid username or password', 'danger')
            return redirect(url_for('login'))
        login_user(user)
        return redirect(url_for('index'))
    return render_template('login.html', title='Login', form=form)


@app.route('/logout')
def logout():
    logout_user()
    return redirect(url_for('login'))


@app.route('/send_password_reset_code', methods=['POST'])
def send_password_reset_code():
    data = request.get_json(force=True)
    email = data.get('email', '').strip().lower()
    if not email:
        return jsonify({'error': 'Email is required.'}), 400

    user = User.query.filter_by(email=email).first()
    if not user:
        return jsonify({'error': 'If this email is registered, a code will be sent.'}), 400

    code = str(random.randint(100000, 999999))
    session['reset_code'] = code
    session['reset_email'] = email

    try:
        html = render_template('email/verify_code.html', code=code)
        send_email(email, "Your Password Reset Code", html)
        return jsonify({'success': 'Verification code sent.'}), 200
    except Exception as e:
        # 捕获包括 SSLZeroReturnError 在内的所有邮件发送异常
        print(f'PASSWORD RESET EMAIL ERROR: {e}')
        return jsonify({'error': f'Could not send email. Please try again later.'}), 500


@app.route('/forgot_password', methods=['GET', 'POST'])
def forgot_password():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    form = ForgotPasswordForm()
    if form.validate_on_submit():
        # 校验邮箱和验证码是否与 session 中存储的一致
        if ('reset_code' not in session or
                session.get('reset_email') != form.email.data.lower() or
                session.get('reset_code') != form.verification_code.data):
            flash('Invalid or expired verification code.', 'danger')
            return render_template('forgot_password.html', title='Forgot Password', form=form)

        session['email_to_reset'] = form.email.data.lower()
        session.pop('reset_code', None)
        session.pop('reset_email', None)
        return redirect(url_for('set_new_password'))

    return render_template('forgot_password.html', title='Forgot Password', form=form)


@app.route('/set_new_password', methods=['GET', 'POST'])
def set_new_password():
    if 'email_to_reset' not in session:
        flash('Invalid request. Please start the password reset process again.', 'warning')
        return redirect(url_for('forgot_password'))

    form = ResetPasswordForm()
    if form.validate_on_submit():
        email = session['email_to_reset']
        user = User.query.filter_by(email=email).first()
        if not user:
            flash('User not found. Please start over.', 'danger')
            return redirect(url_for('forgot_password'))

        user.set_password(form.password.data)
        db.session.commit()

        session.pop('email_to_reset', None)  # 清理 session
        flash('Your password has been successfully reset! You can now log in.', 'success')
        return redirect(url_for('login'))

    return render_template('reset_password.html', title='Set New Password', form=form)


# --- User Pages and History --- #
@app.route('/profile')
@login_required
def profile():
    return render_template('profile.html', user=current_user)


@app.route('/compare', methods=['POST'])
@login_required
def compare():
    essay_ids = request.form.getlist('essay_ids')
    if len(essay_ids) != 2:
        flash('请选择两篇作文进行对比。', 'danger')
        return redirect(url_for('history'))

    essay1 = Essay.query.get(essay_ids[0])
    essay2 = Essay.query.get(essay_ids[1])

    if not essay1 or not essay2 or essay1.user_id != current_user.id or essay2.user_id != current_user.id:
        flash('Unable to compare the selected essays.', 'danger')
        return redirect(url_for('history'))

    analysis1 = essay1.feedback
    analysis2 = essay2.feedback

    return render_template('compare.html', essay1=essay1, essay2=essay2, analysis1=analysis1, analysis2=analysis2)


@app.route('/history')
@login_required
def history():
    essays = Essay.query.filter_by(user_id=current_user.id).order_by(Essay.timestamp.asc()).all()
    chart_data = {
        'dates': [e.timestamp.strftime('%Y-%m-%d') for e in essays],
        'scores': [e.score for e in essays]
    }
    essays_for_table = reversed(essays)
    return render_template('history.html', essays=essays_for_table, chart_data=chart_data)


@app.route('/result/<int:essay_id>')
@login_required
def result(essay_id):
    essay = Essay.query.get_or_404(essay_id)
    if essay.user_id != current_user.id:
        flash('You do not have permission to view this result.', 'danger')
        return redirect(url_for('history'))
    feedback = essay.feedback
    return render_template('result.html', essay=essay, feedback=feedback)


# --- Initialize Tools --- #
spell = SpellChecker()
tool = language_tool_python.LanguageTool('en-US')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    print("Downloading NLTK 'punkt' model...")
    nltk.download('punkt')
    print("Download complete.")

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    print("Downloading NLTK 'punkt_tab' model...")
    nltk.download('punkt_tab')
    print("Download complete.")

print("Loading model... Please wait.")
load_model()
print("Model loaded successfully!")


@app.route('/', methods=['GET', 'POST'])
@login_required
def index():
    if request.method == 'POST':
        essay = request.form.get('essay', '')
        uploaded_file = request.files.get('document')

        if uploaded_file and uploaded_file.filename != '':
            if uploaded_file.filename.endswith('.docx'):
                try:
                    doc = docx.Document(uploaded_file)
                    essay = "\n".join([para.text for para in doc.paragraphs])
                except Exception as e:
                    flash(f'Error reading .docx file: {e}', 'danger')
                    return render_template('index.html', score=None, misspelled_words=None, stats=None, vocab=None,
                                           grammar_errors=None)
            elif uploaded_file.filename.endswith('.pdf'):
                try:
                    pdf_reader = PdfReader(io.BytesIO(uploaded_file.read()))
                    text_from_pdf = ""
                    for page in pdf_reader.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text_from_pdf += page_text + "\n"
                    essay = text_from_pdf
                except Exception as e:
                    flash(f'Error processing .pdf file: {e}', 'danger')
                    return render_template('index.html', score=None, misspelled_words=None, stats=None, vocab=None,
                                           grammar_errors=None)
            else:
                flash('Invalid file type. Please upload a .docx or .pdf file.', 'danger')
                return render_template('index.html', score=None, misspelled_words=None, stats=None, vocab=None,
                                       grammar_errors=None)

        if not essay.strip():
            flash('Please enter an essay or upload a .docx or .pdf file.', 'danger')
            return render_template('index.html', score=None, misspelled_words=None, stats=None, vocab=None,
                                   grammar_errors=None)

        raw_score = score_essay(essay)
        scaled_score = ((raw_score - 1) / (6 - 1)) * 100
        final_score = max(0, min(100, round(scaled_score)))

        words = re.findall(r'\b\w+\b', essay.lower())
        sentences = nltk.sent_tokenize(essay)

        custom_words_str = request.form.get('custom_words', '')
        misspelled = list(spell.unknown(words))
        if custom_words_str:
            user_words = {word.strip().lower() for word in custom_words_str.split(',')}
            misspelled = [word for word in misspelled if word not in user_words]

        word_count = len(words)
        sentence_count = len(sentences)
        avg_sentence_length = round(word_count / sentence_count) if sentence_count > 0 else 0
        stats = {
            'word_count': word_count,
            'sentence_count': sentence_count,
            'avg_sentence_length': avg_sentence_length
        }

        unique_words = set(words)
        lexical_diversity = round(len(unique_words) / word_count * 100) if word_count > 0 else 0
        word_counts = Counter(words)
        overused_words = {word: count for word, count in word_counts.items() if count > 3 and len(word) > 3}
        vocab = {
            'lexical_diversity': lexical_diversity,
            'overused_words': overused_words
        }

        grammar_errors = tool.check(essay)
        serializable_errors = []
        for error in grammar_errors:
            serializable_errors.append({
                'message': error.message,
                'context': error.context,
                'replacements': error.replacements,
                'matched_text': error.matched_text
            })

        feedback_data = {
            'stats': stats,
            'vocab': vocab,
            'grammar_errors': serializable_errors,
            'misspelled_words': list(misspelled)
        }

        new_essay = Essay(
            content=essay,
            score=final_score,
            feedback=feedback_data,
            user_id=current_user.id
        )
        db.session.add(new_essay)
        db.session.commit()

        return render_template(
            'index.html',
            essay=essay,
            score=final_score,
            misspelled_words=misspelled,
            stats=stats,
            vocab=vocab,
            grammar_errors=grammar_errors,
            essay_id=new_essay.id
        )

    return render_template('index.html', score=None, misspelled_words=None, stats=None, vocab=None, grammar_errors=None)


@app.route('/download_pdf/<int:essay_id>')
@login_required
def download_pdf(essay_id):
    essay = Essay.query.get_or_404(essay_id)
    if essay.user_id != current_user.id:
        flash('You do not have permission to download this report.', 'danger')
        return redirect(url_for('history'))

    feedback = essay.feedback
    rendered_html = render_template('pdf_template.html', essay=essay, feedback=feedback)
    pdf = HTML(string=rendered_html).write_pdf()

    return Response(pdf,
                    mimetype='application/pdf',
                    headers={'Content-Disposition': f'attachment;filename=essay_report_{essay.id}.pdf'})


def send_email(to, subject, html_body):
    msg = Message(subject, recipients=[to], html=html_body)
    mail.send(msg)


if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)