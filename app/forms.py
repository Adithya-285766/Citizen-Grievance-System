"""Flask-WTF forms (CSRF token on every form + server-side validation)."""
from flask_wtf import FlaskForm
from flask_wtf.file import FileField
from wtforms import (BooleanField, EmailField, FloatField, HiddenField, PasswordField, SelectField, StringField,
                     TextAreaField)
from wtforms.validators import DataRequired, Email, EqualTo, Length, NumberRange, Optional, Regexp


class RegisterForm(FlaskForm):
    full_name = StringField("Full name", validators=[DataRequired(), Length(2, 80)])
    email = EmailField("Email", validators=[DataRequired(), Email(), Length(max=120)])
    phone = StringField("Phone", validators=[Optional(), Regexp(r"^\+?[0-9 ]{7,15}$", message="Enter a valid phone number")])
    password = PasswordField("Password", validators=[DataRequired(), Length(min=8, message="At least 8 characters")])
    confirm = PasswordField("Confirm password", validators=[DataRequired(), EqualTo("password", "Passwords must match")])


class LoginForm(FlaskForm):
    email = EmailField("Email", validators=[DataRequired(), Email()])
    password = PasswordField("Password", validators=[DataRequired()])
    remember = BooleanField("Remember me")


class ComplaintForm(FlaskForm):
    title = StringField("Complaint title", validators=[DataRequired(), Length(3, 120)])
    description = TextAreaField("Description", validators=[DataRequired(), Length(15, 1000,
                                message="Description must be 15-1000 characters")])
    photo = FileField("Photo (optional)")
    location_source = HiddenField(default="GPS")
    latitude = FloatField("Latitude", validators=[Optional(), NumberRange(-90, 90)])
    longitude = FloatField("Longitude", validators=[Optional(), NumberRange(-180, 180)])
    area_name = SelectField("Area / ward", choices=[], validate_choice=False)
    address_text = StringField("Landmark / address", validators=[Optional(), Length(max=200)])


class OfficerForm(FlaskForm):
    full_name = StringField("Full name", validators=[DataRequired(), Length(2, 80)])
    email = EmailField("Email", validators=[DataRequired(), Email()])
    phone = StringField("Phone", validators=[Optional(), Length(max=15)])
    department_id = SelectField("Department", coerce=int)
    password = PasswordField("Initial password", validators=[DataRequired(), Length(min=8)])


class DepartmentForm(FlaskForm):
    name = StringField("Department name", validators=[DataRequired(), Length(3, 80)])
    code = StringField("Code", validators=[DataRequired(), Length(2, 5)])
    description = StringField("Description", validators=[Optional(), Length(max=300)])
    contact_email = EmailField("Contact email (simulated)", validators=[Optional(), Email()])
